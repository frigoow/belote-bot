package com.cardtable.belot.desktop

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.wrapContentSize
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.ImageComposeScene
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.zIndex
import com.cardtable.platform.AnimatedReactionBubble
import com.cardtable.platform.BubbleColumn
import com.cardtable.platform.FeltTable
import com.cardtable.platform.Gold
import com.cardtable.platform.Ink
import com.cardtable.platform.LocalAppTheme
import com.cardtable.platform.MehanaDecor
import com.cardtable.platform.SpeechBubble
import com.cardtable.platform.Tail
import com.cardtable.platform.Wood
import com.cardtable.platform.tableBackdrop
import com.cardtable.platform.themeById
import org.jetbrains.skia.EncodedImageFormat
import java.io.File
import javax.swing.SwingUtilities
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * Verifies that long speech and animated reaction bubbles on all four seats stay
 * completely inside the enclosing [FeltTable] (including its 48dp rounded corners
 * and next to a landscape side panel) both during `scaleIn` and after settling.
 */
@OptIn(ExperimentalComposeUiApi::class)
class BubbleClampTest {
    private fun <T> edt(block: () -> T): T {
        var r: T? = null
        SwingUtilities.invokeAndWait { r = block() }
        @Suppress("UNCHECKED_CAST")
        return r as T
    }

    private fun runScenario(name: String, w: Int, h: Int, landscape: Boolean) {
        val out = System.getProperty("belot.screenshots")?.takeIf { it.isNotBlank() }?.let(::File)
        var tableRect: Rect? = null
        val bubbleRects = mutableMapOf<String, Rect>()
        var showReactions by mutableStateOf(false)
        var toastCount by mutableStateOf(0)

        fun Modifier.track(key: String) = onGloballyPositioned { c ->
            val cw = c.size.width.toFloat(); val ch = c.size.height.toFloat()
            if (cw > 0f && ch > 0f) {
                val center = c.localToWindow(Offset(cw * 0.5f, ch * 0.5f))
                if (center.x.isFinite() && center.y.isFinite()) {
                    bubbleRects[key] = Rect(center.x - cw * 0.5f, center.y - ch * 0.5f, center.x + cw * 0.5f, center.y + ch * 0.5f)
                }
            }
        }

        val scene = edt {
            ImageComposeScene(w * 2, h * 2, Density(2f)) {
                CompositionLocalProvider(LocalAppTheme provides themeById("mehana")) {
                    val tableBox = @Composable { mod: Modifier ->
                        FeltTable(mod.onGloballyPositioned { c ->
                            val tl = c.localToWindow(Offset.Zero)
                            tableRect = Rect(tl.x, tl.y, tl.x + c.size.width, tl.y + c.size.height)
                        }) {
                            MehanaDecor(toastCount)
                            // Top seat (Partner) — historically most prone to clipping at top/right rounded corner
                            Box(Modifier.align(Alignment.TopCenter).offset(y = 4.dp).zIndex(2f)) {
                                Surface(Modifier.size(34.dp), shape = CircleShape, color = Gold) {
                                    Box(contentAlignment = Alignment.Center) { Text("Г", color = Wood, fontWeight = FontWeight.Bold) }
                                }
                                Box(Modifier.align(Alignment.CenterEnd).offset(x = 10.dp).size(0.dp).wrapContentSize(Alignment.CenterStart, unbounded = true)) {
                                    BubbleColumn(horizontalAlignment = Alignment.Start) {
                                        Column(Modifier.track("top"), horizontalAlignment = Alignment.Start) {
                                            AnimatedReactionBubble(if (showReactions) "Ще ги бием! 💪" else null)
                                            SpeechBubble("Всичко коз · Реконтра", Color(0xFFB71C1C), Tail.Start)
                                            SpeechBubble("Каре валета (200)", Wood, Tail.Start)
                                        }
                                    }
                                }
                            }
                            // Left seat
                            Box(Modifier.align(Alignment.CenterStart).offset(x = 4.dp).zIndex(2f)) {
                                Surface(Modifier.size(34.dp), shape = CircleShape, color = Color(0xFF53301A), border = BorderStroke(1.dp, Ink)) {
                                    Box(contentAlignment = Alignment.Center) { Text("Д", color = Ink, fontWeight = FontWeight.Bold) }
                                }
                                Box(Modifier.align(Alignment.TopCenter).offset(x = (-15).dp, y = (-7).dp).size(0.dp).wrapContentSize(Alignment.BottomStart, unbounded = true)) {
                                    BubbleColumn(horizontalAlignment = Alignment.Start) {
                                        Column(Modifier.track("left"), horizontalAlignment = Alignment.Start) {
                                            AnimatedReactionBubble(if (showReactions) "Благодаря за десетката! 🎁" else null)
                                            SpeechBubble("Четворка (50)", Wood, Tail.BottomStart)
                                        }
                                    }
                                }
                            }
                            // Right seat
                            Box(Modifier.align(Alignment.CenterEnd).offset(x = (-4).dp).zIndex(2f)) {
                                Surface(Modifier.size(34.dp), shape = CircleShape, color = Color(0xFF53301A), border = BorderStroke(1.dp, Ink)) {
                                    Box(contentAlignment = Alignment.Center) { Text("М", color = Ink, fontWeight = FontWeight.Bold) }
                                }
                                Box(Modifier.align(Alignment.TopCenter).offset(x = 15.dp, y = (-7).dp).size(0.dp).wrapContentSize(Alignment.BottomEnd, unbounded = true)) {
                                    BubbleColumn(horizontalAlignment = Alignment.End) {
                                        Column(Modifier.track("right"), horizontalAlignment = Alignment.End) {
                                            AnimatedReactionBubble(if (showReactions) "Каква страхотна ръка! 🤑" else null)
                                            SpeechBubble("Без коз · Контра", Color(0xFFB71C1C), Tail.BottomEnd)
                                        }
                                    }
                                }
                            }
                            // Bottom seat (Human)
                            BubbleColumn(Modifier.align(Alignment.BottomStart).offset(x = 68.dp, y = (-10).dp).zIndex(2f)) {
                                Column(Modifier.track("bottom")) {
                                    AnimatedReactionBubble(if (showReactions) "Заедно до края! 🙌" else null)
                                    SpeechBubble("Белот (20)", Wood, Tail.BottomStart)
                                }
                            }
                        }
                    }
                    Box(Modifier.fillMaxSize().tableBackdrop()) {
                        if (landscape) {
                            Row(Modifier.fillMaxSize()) {
                                tableBox(Modifier.weight(1f).fillMaxHeight().padding(vertical = 8.dp))
                                Box(Modifier.width(196.dp).fillMaxHeight().background(Color(0xB8000000)))
                            }
                        } else {
                            Column(Modifier.fillMaxSize()) {
                                Box(Modifier.fillMaxWidth().padding(top = 72.dp))
                                tableBox(Modifier.fillMaxWidth().weight(1f))
                                Box(Modifier.fillMaxWidth().padding(bottom = 120.dp))
                            }
                        }
                    }
                }
            }
        }

        // Render initial layout, then trigger animated reactions + toast and step through animation frames
        var tNs = 0L
        fun step(ms: Long) { tNs += ms * 1_000_000L; edt { scene.render(tNs) } }
        step(16); step(16)
        edt { showReactions = true; toastCount = 1 }
        // Advance through scaleIn animation (~300ms) + toast peak (~600ms)
        repeat(20) { step(30) }

        val tr = requireNotNull(tableRect) { "$name: tableRect was not measured" }
        // Every bubble stack must lie completely inside the table rect (accounting for 8dp wooden rim = 16px at 2x density)
        val rimPx = 16f
        for ((seat, br) in bubbleRects) {
            assertTrue(br.left >= tr.left + rimPx - 2f, "$name [$seat] left=${br.left} clipped against tableLeft=${tr.left + rimPx}")
            assertTrue(br.right <= tr.right - rimPx + 2f, "$name [$seat] right=${br.right} clipped against tableRight=${tr.right - rimPx}")
            assertTrue(br.top >= tr.top + rimPx - 2f, "$name [$seat] top=${br.top} clipped against tableTop=${tr.top + rimPx}")
            assertTrue(br.bottom <= tr.bottom - rimPx + 2f, "$name [$seat] bottom=${br.bottom} clipped against tableBottom=${tr.bottom - rimPx}")
        }
        assertTrue(bubbleRects.size == 4, "$name: expected 4 tracked bubble stacks, got ${bubbleRects.keys}")

        if (out != null) {
            out.mkdirs()
            val img = edt { scene.render(tNs) }
            File(out, "bubbles-$name.png").writeBytes(img.encodeToData(EncodedImageFormat.PNG)!!.bytes)
        }
        edt { scene.close() }
    }

    @Test
    fun allFourSeatsStayOnScreenPortraitAndLandscape() {
        runScenario("narrow-portrait", 360, 760, landscape = false)
        runScenario("landscape-sidepanel", 900, 560, landscape = true)
    }
}
