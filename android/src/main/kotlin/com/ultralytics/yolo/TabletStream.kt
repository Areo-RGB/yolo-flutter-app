// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

package com.ultralytics.yolo

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.util.Log
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.atomic.AtomicReference

/**
 * Streams camera frames plus the pose computed on this phone to a viewer (the Chronopic counter app on a tablet).
 *
 * TCP server on [PORT], advertised over NSD as [SERVICE_TYPE]. One viewer at a time; a new one replaces the old.
 * Only the newest frame is sent, so a slow link drops frames instead of building latency.
 *
 * Wire format, big-endian:
 *  server → client, per frame, video mode: int MAGIC ("PCM2"), int jpegLength, float zoom, float minZoom,
 *    float maxZoom, float inferenceMs, int keypointCount (0 = no person), keypointCount × (float x, float y,
 *    float conf) with x/y normalized to the upright frame, then the JPEG bytes.
 *  pose-only mode (no image is encoded): int MAGIC_POSE_ONLY ("PCM3"), float zoom, float minZoom, float maxZoom,
 *    float inferenceMs, int frameWidth, int frameHeight (upright), int keypointCount, keypoints as above.
 *  client → server: floats. > 0 is a zoom request (effective zoom, as shown by the YOLOView zoom indicator);
 *    [CMD_POSE_ONLY] / [CMD_VIDEO] switch the mode.
 */
internal class TabletStream(context: Context, private val onZoom: (Float) -> Unit) {
    private class Frame(
        val jpeg: ByteArray?, val width: Int, val height: Int, val keypoints: FloatArray, val inferMs: Float, val zoom: FloatArray
    )

    private val latest = AtomicReference<Frame?>(null)
    private val lock = Object()
    private val jpeg = ByteArrayOutputStream(64 * 1024)
    @Volatile private var running = true
    @Volatile private var client: Socket? = null
    @Volatile private var poseOnly = false
    private var server: ServerSocket? = null
    private val nsd = context.getSystemService(Context.NSD_SERVICE) as NsdManager
    private val nsdListener = object : NsdManager.RegistrationListener {
        override fun onServiceRegistered(info: NsdServiceInfo) = Unit
        override fun onRegistrationFailed(info: NsdServiceInfo, code: Int) { Log.w(TAG, "NSD registration failed $code") }
        override fun onServiceUnregistered(info: NsdServiceInfo) = Unit
        override fun onUnregistrationFailed(info: NsdServiceInfo, code: Int) = Unit
    }

    val hasViewer get() = client != null

    init {
        Thread(::serve, "tablet-stream-server").start()
        Thread(::send, "tablet-stream-sender").start()
    }

    /** Called from the analysis thread after inference; [frame] is the sensor-oriented camera bitmap. */
    fun offer(frame: Bitmap, rotationDegrees: Int, result: YOLOResult, zoom: Float, minZoom: Float, maxZoom: Float) {
        val rotated = rotationDegrees % 180 != 0
        val width = if (rotated) frame.height else frame.width
        val height = if (rotated) frame.width else frame.height
        val image = if (poseOnly) null else {
            val upright = if (rotationDegrees == 0) frame else Bitmap.createBitmap(
                frame, 0, 0, frame.width, frame.height, Matrix().apply { postRotate(rotationDegrees.toFloat()) }, false
            )
            jpeg.reset()
            upright.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, jpeg)
            jpeg.toByteArray()
        }
        // Single person: the most confident detection.
        val best = result.boxes.indices.maxByOrNull { result.boxes[it].conf }
        val person = best?.let { result.keypointsList.getOrNull(it) }
        val keypoints = FloatArray((person?.xyn?.size ?: 0) * 3)
        person?.xyn?.forEachIndexed { i, (x, y) ->
            keypoints[3 * i] = x
            keypoints[3 * i + 1] = y
            keypoints[3 * i + 2] = person.conf[i]
        }
        latest.set(Frame(image, width, height, keypoints, result.inferenceMs.toFloat(), floatArrayOf(zoom, minZoom, maxZoom)))
        synchronized(lock) { lock.notifyAll() }
    }

    fun close() {
        running = false
        runCatching { nsd.unregisterService(nsdListener) }
        runCatching { client?.close() }
        runCatching { server?.close() }
        synchronized(lock) { lock.notifyAll() }
    }

    private fun serve() {
        val socket = runCatching { ServerSocket().apply { reuseAddress = true; bind(InetSocketAddress(PORT)) } }
            .getOrElse { Log.e(TAG, "cannot listen on $PORT", it); return }
        server = socket
        nsd.registerService(
            NsdServiceInfo().apply {
                serviceName = "YOLO ${android.os.Build.MODEL}"
                serviceType = SERVICE_TYPE
                port = PORT
            },
            NsdManager.PROTOCOL_DNS_SD,
            nsdListener
        )
        while (running) {
            val c = runCatching { socket.accept() }.getOrNull() ?: continue
            c.tcpNoDelay = true
            client?.let { runCatching { it.close() } }
            client = c
            poseOnly = false // each viewer starts in video mode and asks for pose-only itself
            Log.i(TAG, "viewer connected: ${c.inetAddress.hostAddress}")
            Thread({
                runCatching {
                    val input = DataInputStream(c.getInputStream())
                    while (true) {
                        when (val value = input.readFloat()) {
                            CMD_POSE_ONLY -> poseOnly = true
                            CMD_VIDEO -> poseOnly = false
                            else -> if (value > 0f) onZoom(value)
                        }
                    }
                }
                if (client === c) client = null
            }, "tablet-stream-reader").start()
        }
    }

    private fun send() {
        var out: DataOutputStream? = null
        var outFor: Socket? = null
        while (running) {
            val frame = latest.getAndSet(null)
            if (frame == null) {
                synchronized(lock) { lock.wait(100) }
                continue
            }
            val c = client ?: continue
            if (outFor !== c) {
                out = DataOutputStream(BufferedOutputStream(c.getOutputStream(), 128 * 1024))
                outFor = c
            }
            runCatching {
                out!!.run {
                    val jpeg = frame.jpeg
                    if (jpeg != null) {
                        writeInt(MAGIC)
                        writeInt(jpeg.size)
                    } else {
                        writeInt(MAGIC_POSE_ONLY)
                    }
                    frame.zoom.forEach(::writeFloat)
                    writeFloat(frame.inferMs)
                    if (jpeg == null) {
                        writeInt(frame.width)
                        writeInt(frame.height)
                    }
                    writeInt(frame.keypoints.size / 3)
                    frame.keypoints.forEach(::writeFloat)
                    jpeg?.let(::write)
                    flush()
                }
            }.onFailure {
                if (client === c) client = null
                runCatching { c.close() }
            }
        }
    }

    companion object {
        private const val TAG = "TabletStream"
        const val PORT = 47210
        const val SERVICE_TYPE = "_posecam._tcp."
        const val MAGIC = 0x50434D32 // "PCM2"
        const val MAGIC_POSE_ONLY = 0x50434D33 // "PCM3"
        const val CMD_POSE_ONLY = -1f
        const val CMD_VIDEO = -2f
        private const val JPEG_QUALITY = 80
    }
}
