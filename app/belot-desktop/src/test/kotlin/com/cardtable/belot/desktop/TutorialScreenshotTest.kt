package com.cardtable.belot.desktop

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.ImageComposeScene
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.Density
import com.cardtable.belot.BULGARIAN_BOT_NAMES
import com.cardtable.belot.BelotController
import com.cardtable.belot.BelotDeck
import com.cardtable.belot.BelotPlatform
import com.cardtable.belot.BelotRoot
import com.cardtable.belot.TutorialScreenContent
import com.cardtable.belot.TutorialState
import com.cardtable.belot.jvm.BelotNative
import com.cardtable.belot.jvm.JniBelotEngine
import com.cardtable.platform.AppConfig
import com.cardtable.platform.LocalAppTheme
import com.cardtable.platform.LocalDeck
import com.cardtable.platform.jvm.FileStorage
import com.cardtable.platform.tableBackdrop
import org.jetbrains.skia.EncodedImageFormat
import java.io.File
import java.nio.file.Files
import javax.swing.SwingUtilities
import kotlin.test.Test

@OptIn(ExperimentalComposeUiApi::class)
class TutorialScreenshotTest {
    private fun <T> edt(block: () -> T): T {
        var r: T? = null
        SwingUtilities.invokeAndWait { r = block() }
        @Suppress("UNCHECKED_CAST")
        return r as T
    }

    private fun renderTutorialScene(
        platform: BelotPlatform,
        w: Int,
        h: Int,
        lang: String,
        stepIndex: Int,
        action: (TutorialState) -> Unit = {},
        outFile: File?,
    ) {
        var c: BelotController? = null
        val state = TutorialState(stepIndex)
        val scene = edt {
            ImageComposeScene(w * 2, h * 2, Density(2f)) {
                MaterialTheme {
                    val controller = androidx.compose.runtime.remember {
                        BelotController(platform).also {
                            it.chooseEnglish(lang == "en")
                            c = it
                        }
                    }
                    androidx.compose.runtime.DisposableEffect(controller) { onDispose { controller.close() } }
                    CompositionLocalProvider(
                        LocalAppTheme provides controller.theme,
                        LocalDeck provides BelotDeck,
                    ) {
                        Box(Modifier.fillMaxSize().tableBackdrop()) {
                            TutorialScreenContent(
                                c = controller,
                                state = state,
                                onClose = {},
                                onStartGame = {},
                            )
                        }
                    }
                }
            }
        }
        var tNs = 0L
        fun step(ms: Long = 32) {
            tNs += ms * 1_000_000L
            edt { scene.render(tNs) }
        }
        step()
        edt { action(state) }
        repeat(8) { step(40) }
        val img = edt { scene.render(tNs) }
        if (outFile != null) {
            outFile.parentFile?.mkdirs()
            outFile.writeBytes(img.encodeToData(EncodedImageFormat.PNG)!!.bytes)
        }
        edt {
            c?.close()
            scene.close()
        }
    }

    @Test
    fun renderTutorialScreensPortraitAndLandscape() {
        val out = System.getProperty("belot.screenshots")?.takeIf { it.isNotBlank() }?.let(::File)
        val resources = File(System.getProperty("compose.application.resources.dir"))
        BelotNative.load = { System.load(File(resources, "native/" + System.mapLibraryName("belot_mobile")).absolutePath) }
        AppConfig.botNames = BULGARIAN_BOT_NAMES
        val engine = JniBelotEngine(File(resources, "models").path)
        val platform = BelotPlatform(engine, FileStorage(Files.createTempDirectory("belot-tut").toFile()), {}, System::currentTimeMillis, "en")

        // Lobby with tutorial entry point
        var lobbyCtrl: BelotController? = null
        val lobbyScene = edt {
            ImageComposeScene(411 * 2, 914 * 2, Density(2f)) { BelotRoot(platform) { lobbyCtrl = it } }
        }
        edt { lobbyCtrl?.chooseEnglish(true); lobbyScene.render(16_000_000L) }
        val lobbyImg = edt { lobbyScene.render(64_000_000L) }
        out?.let {
            it.mkdirs()
            File(it, "tut-0-lobby-en.png").writeBytes(lobbyImg.encodeToData(EncodedImageFormat.PNG)!!.bytes)
        }
        edt { lobbyScene.close() }

        // Key tutorial states in Portrait (411x914) and Landscape (900x560)
        renderTutorialScene(platform, 411, 914, "en", 0, {}, out?.let { File(it, "tut-1-welcome-en.png") })
        renderTutorialScene(platform, 411, 914, "en", 1, {
            it.onCardTap(0 * 8 + 3) // wrong 10♣ -> feedback banner
            it.toggleHint()         // highlight J♥
        }, out?.let { File(it, "tut-2-trump-hint-en.png") })
        renderTutorialScene(platform, 900, 560, "en", 1, { it.toggleHint() }, out?.let { File(it, "tut-3-landscape-en.png") })
        renderTutorialScene(platform, 411, 914, "en", 4, {}, out?.let { File(it, "tut-4-auction-en.png") })
        renderTutorialScene(platform, 411, 914, "bg", 11, {}, out?.let { File(it, "tut-5-declarations-bg.png") })
        renderTutorialScene(platform, 411, 914, "en", 13, { it.onCardTap(2 * 8 + 6) }, out?.let { File(it, "tut-6-belot-prompt-en.png") })
        renderTutorialScene(platform, 411, 914, "en", 15, {}, out?.let { File(it, "tut-7-quiz-en.png") })
        renderTutorialScene(platform, 411, 914, "bg", 22, {}, out?.let { File(it, "tut-8-complete-bg.png") })
    }
}
