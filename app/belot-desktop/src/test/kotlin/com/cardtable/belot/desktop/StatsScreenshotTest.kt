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
import com.cardtable.belot.BelotStatsScreen
import com.cardtable.belot.DealRecord
import com.cardtable.belot.RecentDealsStore
import com.cardtable.belot.jvm.BelotNative
import com.cardtable.belot.jvm.JniBelotEngine
import com.cardtable.platform.AppConfig
import com.cardtable.platform.LocalAppTheme
import com.cardtable.platform.LocalDeck
import com.cardtable.platform.StatsStore
import com.cardtable.platform.jvm.FileStorage
import com.cardtable.platform.tableBackdrop
import org.jetbrains.skia.EncodedImageFormat
import java.io.File
import java.nio.file.Files
import javax.swing.SwingUtilities
import kotlin.test.Test

@OptIn(ExperimentalComposeUiApi::class)
class StatsScreenshotTest {
    private fun <T> edt(block: () -> T): T {
        var r: T? = null
        SwingUtilities.invokeAndWait { r = block() }
        @Suppress("UNCHECKED_CAST")
        return r as T
    }

    private fun seedProfileStats(dir: File) {
        val storage = FileStorage(dir)
        val ss = StatsStore(storage, "p1") { 1_700_000_000_000L }
        ss.update { c ->
            c.add("hands", 64)
            c.add("hands_won", 41)
            c.add("hands_lost", 21)
            c.add("passed_deals", 5)
            c.add("score_for", 812)
            c.add("score_against", 588)
            c.add("points_for", 8120)
            c.add("points_against", 5880)
            c.add("contracts_us", 34)
            c.add("contracts_us_made", 28)
            c.add("contracts_us_inside", 4)
            c.add("contracts_us_tied", 2)
            c.add("contracts_mine", 19)
            c.add("contracts_mine_made", 16)
            c.add("contracts_mine_inside", 3)
            c.add("contracts_partner", 15)
            c.add("contracts_partner_made", 12)
            c.add("contracts_partner_inside", 1)
            c.add("contracts_them", 30)
            c.add("contracts_them_set", 9)
            c.add("hanging_deals", 6)
            c.add("hanging_won", 4)
            c.add("hanging_points_won", 48)
            c.add("big_deals_200", 7)
            c.add("capots_for", 3)
            c.add("capots_against", 1)
            c.add("hand_streak", 4)
            c.add("best_hand_streak", 9)
            c.add("doubled_hands", 8)
            c.add("doubled_won", 6)
            c.add("redoubled_hands", 2)
            c.add("redoubled_won", 2)
            c.add("my_doubles", 5)
            c.add("my_doubles_won", 4)
            c.add("declarations_mine", 14)
            c.add("declaration_points_mine", 450)
            c.add("declarations_cancelled_mine", 4)
            c.add("declaration_points_against", 310)
            c.add("declarations_team", 24)
            c.add("declaration_points_team", 720)
            c.add("belots_mine", 5)
            c.add("belots_team", 9)
            c.add("belots_them", 4)
            c.add("tierces_mine", 6)
            c.add("quartes_mine", 2)
            c.add("quintes_mine", 1)
            c.add("carres_mine", 0)
            c.add("tricks_us", 294)
            c.add("tricks_them", 218)
            c.add("tricks_mine", 156)
            c.add("last_tricks_us", 40)
            c.add("last_tricks_them", 24)
            c.add("best_deal_points", 82)
            c.add("best_deal_raw", 278)
            c.add("hints_used", 31)
            c.add("human_decisions_bid", 148)
            c.add("human_decisions_play", 422)
            c.add("hints_resolved", 30)
            c.add("hints_followed", 21)
            c.add("hints_overridden", 9)
            c.add("hints_bid", 11)
            c.add("hints_bid_followed", 8)
            c.add("hints_bid_overridden", 3)
            c.add("hints_play", 19)
            c.add("hints_play_followed", 13)
            c.add("hints_play_overridden", 6)
            c.add("hint_override_loss_tenths", 243)
            c.add("hint_override_loss_samples", 9)
            c.add("hints_override_close", 5)
            c.add("hints_override_bold", 4)
            c.add("hint_followed_deals", 16)
            c.add("hint_followed_deals_won", 12)
            c.add("hint_override_deals", 8)
            c.add("hint_override_deals_won", 4)
            c.add("match_pts_for", 1833)
            c.add("match_pts_against", 1580)
            c.add("match_deals_total", 79)
            c.add("close_matches", 4)
            c.add("close_matches_won", 3)

            // Cognitive & pace metrics
            c.add("think_total_cs", 125_400); c.add("think_total_count", 570)
            c.add("think_forced_cs", 14_760); c.add("think_forced_count", 164)
            c.add("think_bid_cs", 42_920); c.add("think_bid_count", 148)
            c.add("think_play_cs", 82_480); c.add("think_play_count", 422)
            c.add("think_fast", 228); c.add("think_medium", 256); c.add("think_deep", 86)
            c.add("think_simple_cs", 37_400); c.add("think_simple_count", 220)
            c.add("think_complex_cs", 45_080); c.add("think_complex_count", 202)
            c.add("think_early_cs", 54_740); c.add("think_early_count", 238)
            c.add("think_late_cs", 27_740); c.add("think_late_count", 184)
            c.add("think_longest_cs", 1480)
            c.add("deals_fast", 38); c.add("deals_fast_won", 26)
            c.add("deals_deliberate", 26); c.add("deals_deliberate_won", 15)
            c.add("bounce_back_opps", 20); c.add("bounce_back_wins", 14)
            c.add("momentum_opps", 40); c.add("momentum_wins", 26)

            // Contract kinds & trump suits
            c.add("contract_suit", 38); c.add("contract_suit_won", 25)
            c.add("contract_suit_pts_for", 412); c.add("contract_suit_pts_against", 268)
            c.add("contract_at", 16); c.add("contract_at_won", 10)
            c.add("contract_at_pts_for", 246); c.add("contract_at_pts_against", 184)
            c.add("contract_nt", 10); c.add("contract_nt_won", 6)
            c.add("contract_nt_pts_for", 154); c.add("contract_nt_pts_against", 136)

            c.add("suit_0", 8); c.add("suit_0_won", 5)
            c.add("suit_1", 9); c.add("suit_1_won", 6)
            c.add("suit_2", 11); c.add("suit_2_won", 8)
            c.add("suit_3", 10); c.add("suit_3_won", 6)

            // Bot strength breakdown
            c.add("lvl_0_hands", 12); c.add("lvl_0_hands_won", 10)
            c.add("lvl_0_score_for", 182); c.add("lvl_0_score_against", 88)
            c.add("lvl_0_matches", 2); c.add("lvl_0_matches_won", 2)
            c.add("lvl_1_hands", 20); c.add("lvl_1_hands_won", 13)
            c.add("lvl_1_score_for", 260); c.add("lvl_1_score_against", 190)
            c.add("lvl_1_matches", 4); c.add("lvl_1_matches_won", 3)
            c.add("lvl_2_hands", 32); c.add("lvl_2_hands_won", 18)
            c.add("lvl_2_score_for", 370); c.add("lvl_2_score_against", 310)
            c.add("lvl_2_matches", 6); c.add("lvl_2_matches_won", 3)
        }
        val matchScores = listOf(
            162 to 114, 155 to 128, 118 to 158, 171 to 96, 154 to 141, 132 to 156,
            168 to 121, 109 to 153, 159 to 137, 174 to 108, 145 to 161, 166 to 119,
        )
        matchScores.forEach { (us, them) -> ss.recordResult(true, us, them) }

        val rds = RecentDealsStore(storage, "p1")
        listOf(
            DealRecord(3, 0, true, true, 14, 2, 138, 24, false, false, false, 6, 2, true),
            DealRecord(6, 1, false, false, 0, 52, 92, 166, false, false, false, 2, 2, false),
            DealRecord(4, 0, true, false, 18, 0, 180, 0, true, false, false, 8, 2, true),
            DealRecord(5, 0, true, true, 16, 10, 160, 100, false, false, false, 5, 1, false),
            DealRecord(2, 1, true, true, 0, 32, 68, 94, false, true, false, 3, 2, false),
            DealRecord(1, 0, false, false, 16, 0, 96, 66, false, true, false, 5, 2, false),
            DealRecord(6, 0, true, false, 20, 6, 202, 56, false, false, false, 6, 2, true),
            DealRecord(3, 2, true, true, 64, 0, 128, 34, false, false, false, 6, 2, true),
            DealRecord(5, 0, false, false, 8, 18, 80, 180, false, false, false, 3, 2, false),
            DealRecord(4, 0, true, true, 12, 4, 120, 42, false, false, false, 5, 1, false),
            DealRecord(2, 0, true, false, 11, 5, 112, 50, false, false, false, 5, 2, false),
            DealRecord(6, 0, false, false, 10, 16, 98, 160, false, false, false, 3, 2, false),
            DealRecord(3, 0, true, true, 14, 2, 140, 22, false, false, false, 6, 2, true),
            DealRecord(1, 1, false, false, 32, 0, 96, 66, false, true, false, 5, 2, false),
            DealRecord(5, 0, true, true, 17, 9, 170, 90, false, false, false, 5, 2, false),
            DealRecord(4, 0, true, false, 13, 3, 130, 32, false, false, false, 6, 2, false),
        ).forEach { rds.append(it) }
    }

    @Test
    fun renderStatsScreensPortraitAndLandscape() {
        val out = System.getProperty("belot.screenshots")?.takeIf { it.isNotBlank() }?.let(::File)
        val resources = File(System.getProperty("compose.application.resources.dir"))
        BelotNative.load = { System.load(File(resources, "native/" + System.mapLibraryName("belot_mobile")).absolutePath) }
        AppConfig.botNames = BULGARIAN_BOT_NAMES
        val engine = JniBelotEngine(File(resources, "models").path)
        val storageDir = Files.createTempDirectory("belot-stats").toFile()
        seedProfileStats(storageDir)
        val platform = BelotPlatform(engine, FileStorage(storageDir), {}, System::currentTimeMillis, "en")

        fun render(fileName: String, w: Int, h: Int, lang: String, lobby: Boolean) {
            var ctrl: BelotController? = null
            val scene = edt {
                ImageComposeScene(w * 2, h * 2, Density(2f)) {
                    if (lobby) {
                        BelotRoot(platform) { ctrl = it }
                    } else {
                        MaterialTheme {
                            val controller = androidx.compose.runtime.remember {
                                BelotController(platform).also {
                                    it.chooseEnglish(lang == "en")
                                    ctrl = it
                                }
                            }
                            androidx.compose.runtime.DisposableEffect(controller) { onDispose { controller.close() } }
                            CompositionLocalProvider(
                                LocalAppTheme provides controller.theme,
                                LocalDeck provides BelotDeck,
                            ) {
                                Box(Modifier.fillMaxSize().tableBackdrop()) {
                                    BelotStatsScreen(controller) {}
                                }
                            }
                        }
                    }
                }
            }
            edt {
                ctrl?.chooseEnglish(lang == "en")
                scene.render(16_000_000L)
            }
            val img = edt { scene.render(64_000_000L) }
            out?.let {
                it.mkdirs()
                File(it, fileName).writeBytes(img.encodeToData(EncodedImageFormat.PNG)!!.bytes)
            }
            edt {
                ctrl?.close()
                scene.close()
            }
        }

        render("stats-0-lobby-en.png", 411, 914, "en", lobby = true)
        render("stats-1-portrait-en.png", 411, 2180, "en", lobby = false)
        render("stats-2-portrait-bg.png", 411, 2180, "bg", lobby = false)
        render("stats-3-landscape-en.png", 920, 1420, "en", lobby = false)
    }
}
