// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

package com.ultralytics.yolo

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.Bundle
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import android.util.Size
import android.view.Surface
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import java.io.File
import java.util.concurrent.Executors

/**
 * Headless pose streaming: back camera → YOLO pose → [TabletStream], with no preview, no overlay and no Flutter UI.
 * Runs as a camera foreground service, so the phone's screen can be off; only the viewer (tablet) shows anything.
 *
 * Start it from the "Pose → Tablet" launcher entry ([TabletStreamLauncher]); stop it from its notification. Uses the
 * first `*pose*.tflite` the example app has downloaded (yolo26n-pose preferred). Assumes the phone stands upright.
 */
@SuppressLint("NewApi") // personal fork, Android 14+ phones only
class TabletStreamService : Service(), LifecycleOwner {
    private val lifecycleRegistry = LifecycleRegistry(this)
    override val lifecycle: Lifecycle get() = lifecycleRegistry

    private val analysisExecutor = Executors.newSingleThreadExecutor()
    private var predictor: Predictor? = null
    private var stream: TabletStream? = null
    private var camera: Camera? = null
    private var wakeLock: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }
        if (predictor != null) return START_NOT_STICKY // already running
        val model = findPoseModel()
        startForeground(
            NOTIFICATION_ID,
            notification(if (model == null) "No pose model: open the app and download YOLO26n Pose" else "Streaming ${model.name}"),
            ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA
        )
        if (model == null) {
            stopSelf()
            return START_NOT_STICKY
        }
        lifecycleRegistry.currentState = Lifecycle.State.STARTED
        // Keep the CPU running with the screen off; camera + GPU inference continue under the foreground service.
        wakeLock = (getSystemService(Context.POWER_SERVICE) as PowerManager)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "yolo:tablet-stream").apply { acquire() }
        analysisExecutor.execute {
            runCatching { Predictor.create(this, model.absolutePath, YOLOTask.POSE, emptyList(), useGpu = true) }
                .onSuccess { p ->
                    predictor = p
                    ContextCompat.getMainExecutor(this).execute(::startCamera)
                }
                .onFailure {
                    Log.e(TAG, "model load failed", it)
                    stopSelf()
                }
        }
        return START_NOT_STICKY
    }

    private fun startCamera() {
        if (lifecycleRegistry.currentState == Lifecycle.State.DESTROYED) return
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            if (lifecycleRegistry.currentState == Lifecycle.State.DESTROYED) return@addListener
            val provider = future.get()
            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(
                    ResolutionSelector.Builder()
                        .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                        .setResolutionStrategy(
                            ResolutionStrategy(Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)
                        )
                        .build()
                )
                .setTargetRotation(Surface.ROTATION_0) // no display: frames are rotated to the phone's portrait
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis.setAnalyzer(analysisExecutor, ::onFrame)
            camera = provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, analysis)
            stream = TabletStream(this) { zoom -> camera?.cameraControl?.setZoomRatio(zoom) }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun onFrame(proxy: ImageProxy) {
        try {
            val s = stream ?: return
            val p = predictor ?: return
            if (!s.hasViewer) return // nothing is shown anywhere: skip inference entirely
            val bitmap = ImageUtils.toBitmap(proxy) ?: return
            val rotation = proxy.imageInfo.rotationDegrees
            val rotated = rotation % 180 != 0
            (p as? BasePredictor)?.apply {
                isFrontCamera = false
                cameraRotationDegrees = rotation
            }
            val result = p.predict(
                bitmap,
                if (rotated) proxy.height else proxy.width,
                if (rotated) proxy.width else proxy.height,
                rotateForCamera = true,
                isLandscape = false
            )
            val zoom = camera?.cameraInfo?.zoomState?.value
            s.offer(bitmap, rotation, result, zoom?.zoomRatio ?: 1f, zoom?.minZoomRatio ?: 1f, zoom?.maxZoomRatio ?: 1f)
        } catch (e: Exception) {
            Log.e(TAG, "frame failed", e)
        } finally {
            proxy.close()
        }
    }

    /** The example app stores downloaded models under app_flutter/; take a pose .tflite, yolo26n first. */
    private fun findPoseModel(): File? =
        getDir("flutter", Context.MODE_PRIVATE).walkTopDown()
            .filter { it.isFile && it.name.endsWith(".tflite") && "pose" in it.name }
            .sortedBy { if (it.name.startsWith("yolo26n-pose")) 0 else 1 }
            .firstOrNull()

    private fun notification(text: String): Notification {
        val manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(NotificationChannel(CHANNEL, "Tablet stream", NotificationManager.IMPORTANCE_LOW))
        val stop = PendingIntent.getService(
            this, 0, Intent(this, TabletStreamService::class.java).setAction(ACTION_STOP), PendingIntent.FLAG_IMMUTABLE
        )
        return Notification.Builder(this, CHANNEL)
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setContentTitle("Pose → Tablet")
            .setContentText(text)
            .setOngoing(true)
            .addAction(Notification.Action.Builder(null, "Stop", stop).build())
            .build()
    }

    override fun onDestroy() {
        lifecycleRegistry.currentState = Lifecycle.State.DESTROYED // unbinds the camera
        stream?.close()
        analysisExecutor.execute { (predictor as? BasePredictor)?.close() }
        analysisExecutor.shutdown()
        wakeLock?.takeIf { it.isHeld }?.release()
        super.onDestroy()
    }

    companion object {
        private const val TAG = "TabletStreamService"
        private const val CHANNEL = "tablet_stream"
        private const val NOTIFICATION_ID = 47210
        const val ACTION_STOP = "com.ultralytics.yolo.STOP_TABLET_STREAM"
    }
}

/** Launcher entry: gets the camera/notification permissions, starts [TabletStreamService], and closes. */
@SuppressLint("NewApi")
class TabletStreamLauncher : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val missing = arrayOf(Manifest.permission.CAMERA, Manifest.permission.POST_NOTIFICATIONS)
            .filter { checkSelfPermission(it) != PackageManager.PERMISSION_GRANTED }
        if (missing.isEmpty()) start() else requestPermissions(missing.toTypedArray(), 1)
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) start() else finish()
    }

    private fun start() {
        startForegroundService(Intent(this, TabletStreamService::class.java))
        finish()
    }
}
