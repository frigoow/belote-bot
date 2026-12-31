package com.cardtable.belot

import com.cardtable.platform.Counters
import com.cardtable.platform.Lang
import com.cardtable.platform.Stats
import com.cardtable.platform.StatsStore
import com.cardtable.platform.Storage
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

private class MemoryStorage : Storage {
    private val map = mutableMapOf<String, String>()
    override fun read(name: String): String? = map[name]
    override fun write(name: String, text: String) { map[name] = text }
    override fun delete(name: String) { map.remove(name) }
    override fun exists(name: String): Boolean = name in map
    override fun rename(from: String, to: String): Boolean {
        val v = map.remove(from) ?: return false
        map[to] = v
        return true
    }
}

class BelotStatsTest {
    private val originalLang = Lang.code

    @AfterTest
    fun restoreLang() {
        Lang.code = originalLang
    }

    private fun sampleView(
        contract: Int,
        contractSeat: Int,
        doubling: Int = 0,
        us: Int,
        them: Int,
        rawUs: Int,
        rawThem: Int,
        capot: Boolean = false,
        winners: List<Int> = listOf(0, 2, 1, 0, 2, 3, 0, 2),
        declared: List<Declaration> = emptyList(),
        log: List<LogEntry> = emptyList(),
        phase: Phase = Phase.DEAL_OVER,
    ) = BelotView(
        me = HUMAN,
        phase = phase,
        toMove = -1,
        first = 0,
        dealNo = 1,
        match = true,
        hand = emptyList(),
        handCounts = listOf(0, 0, 0, 0),
        legal = emptyList(),
        contract = contract,
        contractSeat = contractSeat,
        doubling = doubling,
        offered = emptyList(),
        log = log,
        winners = winners,
        cardPoints = listOf(rawUs, rawThem),
        score = listOf(us, them),
        hanging = 0,
        result = DealResult(
            points = listOf(us, them),
            raw = listOf(rawUs, rawThem),
            capot = capot,
            hanging = 0,
            declared = declared,
        ),
        winner = -1,
    )

    @Test
    fun recordsContractKindSuitLevelDeclarationsTricksAndBests() {
        val c = Counters(mutableMapOf())

        // Deal 1: Hearts contract by You, won 14-4, Tierce + Belot by You, 6/8 tricks + last trick
        val v1 = sampleView(
            contract = 3,
            contractSeat = HUMAN,
            us = 14,
            them = 4,
            rawUs = 142,
            rawThem = 40,
            winners = listOf(0, 2, 1, 0, 3, 2, 0, 2),
            declared = listOf(
                Declaration(HUMAN, type = 1, scored = 1, cards = listOf(22, 21)),
                Declaration(HUMAN, type = 2, scored = 1, cards = listOf(20, 21, 22)),
                Declaration(1, type = 2, scored = 0, cards = listOf(0, 1, 2)),
            ),
        )
        recordDealStats(c, v1, level = 2)

        // Deal 2: All Trumps doubled & redoubled by You, won 82-0, Capot, Quarte + Belot
        val v2 = sampleView(
            contract = 6,
            contractSeat = 2,
            doubling = 2,
            us = 82,
            them = 0,
            rawUs = 258,
            rawThem = 0,
            capot = true,
            winners = List(8) { if (it % 2 == 0) 0 else 2 },
            declared = listOf(
                Declaration(HUMAN, type = 3, scored = 1, cards = listOf(0, 1, 2, 3)),
                Declaration(2, type = 1, scored = 1, cards = listOf(13, 14)),
            ),
            log = listOf(
                LogEntry.Bid(2, 6),
                LogEntry.Bid(3, 7),
                LogEntry.Bid(HUMAN, 8),
            ),
        )
        recordDealStats(c, v2, level = 1)

        // Deal 3: No Trumps, lost 6-20
        val v3 = sampleView(
            contract = 5,
            contractSeat = 1,
            us = 6,
            them = 20,
            rawUs = 60,
            rawThem = 200,
            winners = listOf(1, 3, 1, 0, 3, 1, 3, 1),
        )
        recordDealStats(c, v3, level = 0)

        assertEquals(3, c["hands"])
        assertEquals(2, c["hands_won"])
        assertEquals(1, c["hands_lost"])
        assertEquals(1, c["contract_suit"])
        assertEquals(1, c["contract_suit_won"])
        assertEquals(1, c["suit_2"])
        assertEquals(1, c["suit_2_won"])
        assertEquals(1, c["contract_at"])
        assertEquals(1, c["contract_at_won"])
        assertEquals(1, c["contract_nt"])
        assertEquals(0, c["contract_nt_won"])

        assertEquals(1, c["lvl_2_hands"])
        assertEquals(1, c["lvl_2_hands_won"])
        assertEquals(1, c["lvl_1_hands"])
        assertEquals(1, c["lvl_0_hands"])
        assertEquals(0, c["lvl_0_hands_won"])

        assertEquals(1, c["doubled_hands"])
        assertEquals(1, c["doubled_won"])
        assertEquals(1, c["redoubled_hands"])
        assertEquals(1, c["redoubled_won"])
        assertEquals(1, c["my_doubles"])
        assertEquals(1, c["my_doubles_won"])

        assertEquals(3, c["declarations_mine"])
        assertEquals(90, c["declaration_points_mine"])
        assertEquals(4, c["declarations_team"])
        assertEquals(110, c["declaration_points_team"])
        assertEquals(1, c["belots_mine"])
        assertEquals(2, c["belots_team"])
        assertEquals(1, c["tierces_mine"])
        assertEquals(1, c["quartes_mine"])
        assertEquals(1, c["capots_for"])

        assertEquals(15, c["tricks_us"])
        assertEquals(9, c["tricks_them"])
        assertEquals(8, c["tricks_mine"])
        assertEquals(2, c["last_tricks_us"])
        assertEquals(1, c["last_tricks_them"])
        assertEquals(82, c["best_deal_points"])
        assertEquals(258, c["best_deal_raw"])
    }

    @Test
    fun insideVsTieClassificationAndPassedDeals() {
        val c = Counters(mutableMapOf())

        // Passed-out deal
        val passed = sampleView(contract = 0, contractSeat = -1, us = 0, them = 0, rawUs = 0, rawThem = 0)
        recordDealStats(c, passed, level = 2)
        assertEquals(1, c["passed_deals"])
        assertEquals(0, c["hands"])

        // Opponents bid Spades, went INSIDE (us=16, them=0, rawUs=90, rawThem=72)
        val oppInside = sampleView(contract = 4, contractSeat = 1, us = 16, them = 0, rawUs = 90, rawThem = 72)
        recordDealStats(c, oppInside, level = 2)
        assertEquals(1, c["contracts_them"])
        assertEquals(1, c["contracts_them_set"])

        // Opponents bid Clubs, DOUBLED TIE (us=0, them=0, rawUs=81, rawThem=81) -> NOT a set!
        val doubledTie = sampleView(contract = 1, contractSeat = 3, doubling = 1, us = 0, them = 0, rawUs = 81, rawThem = 81)
        recordDealStats(c, doubledTie, level = 2)
        assertEquals(2, c["contracts_them"])
        assertEquals(1, c["contracts_them_set"], "A 0-0 doubled tie must not count as setting opponents")

        // We bid Diamonds, went INSIDE (us=0, them=16, rawUs=70, rawThem=92)
        val usInside = sampleView(contract = 2, contractSeat = HUMAN, us = 0, them = 16, rawUs = 70, rawThem = 92)
        recordDealStats(c, usInside, level = 2)
        assertEquals(1, c["contracts_us_inside"])
        assertEquals(1, c["contracts_mine_inside"])
        assertEquals(0, c["contracts_us_made"])

        // We bid Diamonds, normal TIE (us=0, them=8, rawUs=81, rawThem=81)
        val usTie = sampleView(contract = 2, contractSeat = 2, us = 0, them = 8, rawUs = 81, rawThem = 81)
        recordDealStats(c, usTie, level = 2)
        assertEquals(1, c["contracts_us_tied"])
        assertEquals(1, c["contracts_us_inside"], "Normal tie is not inside")
    }

    @Test
    fun recentDealsStoreCapsAndClears() {
        val storage = MemoryStorage()
        val store = RecentDealsStore(storage, "p1")
        assertTrue(store.load().isEmpty())

        assertNull(buildDealRecord(sampleView(0, -1, us = 0, them = 0, rawUs = 0, rawThem = 0), 2))
        val rec = buildDealRecord(sampleView(3, HUMAN, doubling = 1, us = 24, them = 8, rawUs = 120, rawThem = 42), 2)
        assertNotNull(rec)
        assertTrue(rec.ourContract)
        assertTrue(rec.myContract)
        assertFalse(rec.inside)

        repeat(35) { i ->
            store.append(rec.copy(us = i + 1))
        }
        val loaded = store.load()
        assertEquals(RecentDealsStore.MAX_DEALS, loaded.size)
        assertEquals(6, loaded.first().us)
        assertEquals(35, loaded.last().us)

        store.clear()
        assertTrue(store.load().isEmpty())
    }

    @Test
    fun statsFormattingAndMatchLevelCounters() {
        val storage = MemoryStorage()
        val ss = StatsStore(storage, "p1") { 1_700_000_000_000L }
        val updated = ss.update { c ->
            c.add("hands", 4)
            c.add("hands_won", 3)
            c.add("score_for", 50)
            c.add("score_against", 30)
            c.add("hints_used", 2)
            recordMatchLevelStats(c, match = true, us = 160, them = 110, level = 2)
        }
        assertEquals(1, updated["lvl_2_matches"])
        assertEquals(1, updated["lvl_2_matches_won"])

        Lang.code = "en"
        assertEquals(0.75f, updated.winRatio("hands_won", "hands"))
        assertEquals("+5.0", updated.netAvg("score_for", "score_against", "hands"))
        assertEquals("0.5", updated.ratioText("hints_used", "hands"))

        Lang.code = "bg"
        assertEquals("+5,0", updated.netAvg("score_for", "score_against", "hands"))
        assertEquals("–", Stats(emptyMap(), emptyList()).netAvg("score_for", "score_against", "hands"))
    }

    @Test
    fun hintTrackingAndOverrideMetrics() {
        val m = mutableMapOf<String, Int>()
        val c = Counters(m)
        repeat(4) { recordHumanDecision(c, Phase.BID) }
        repeat(6) { recordHumanDecision(c, Phase.PLAY) }

        val bidHint = Hint(mapOf(ACTION_BID + 3 to 18.0, ACTION_BID to 12.0), pick = ACTION_BID + 3)
        c.add("hints_used", 4)
        recordHintDecision(c, Phase.BID, bidHint, ACTION_BID + 3) // follow
        recordHintDecision(c, Phase.BID, bidHint, ACTION_BID)     // bold override (-6.0 pts)

        val playHint = Hint(mapOf(21 to 14.5, 5 to 14.0), pick = 21)
        recordHintDecision(c, Phase.PLAY, playHint, ACTION_PLAY_NO_BELOT + 21) // follow w/o Belot
        recordHintDecision(c, Phase.PLAY, playHint, 5)                         // close override (-0.5 pts)

        assertEquals(4, c["human_decisions_bid"])
        assertEquals(6, c["human_decisions_play"])
        assertEquals(4, c["hints_resolved"])
        assertEquals(2, c["hints_followed"])
        assertEquals(2, c["hints_overridden"])
        assertEquals(2, c["hints_bid"])
        assertEquals(1, c["hints_bid_followed"])
        assertEquals(1, c["hints_bid_overridden"])
        assertEquals(2, c["hints_play"])
        assertEquals(1, c["hints_play_followed"])
        assertEquals(1, c["hints_play_overridden"])
        assertEquals(65, c["hint_override_loss_tenths"])
        assertEquals(2, c["hint_override_loss_samples"])
        assertEquals(1, c["hints_override_close"])
        assertEquals(1, c["hints_override_bold"])

        Lang.code = "en"
        val stats = Stats(m, emptyList())
        assertEquals("40%", stats.hintsDecisionRate())
        assertEquals("3.3", stats.hintOverrideAvgLoss())
    }

    @Test
    fun partnerContractsHangingPotsBigDealsAndMatchAverages() {
        val m = mutableMapOf<String, Int>()
        val c = Counters(m)
        val v = sampleView(
            contract = 3,
            contractSeat = 2, // partner
            us = 28,
            them = 0,
            rawUs = 210,
            rawThem = 32,
            declared = listOf(
                Declaration(HUMAN, type = 2, scored = 0, cards = listOf(0, 1, 2)), // cancelled
                Declaration(1, type = 2, scored = 1, cards = listOf(8, 9, 10)),    // opp 20 pts
            ),
        )
        recordDealStats(
            c, v, level = 2,
            hangingBefore = 12,
            dealHintFollowed = true,
            dealHintOverridden = true,
        )
        val vFollow = sampleView(contract = 4, contractSeat = 2, us = 16, them = 6, rawUs = 120, rawThem = 42)
        recordDealStats(
            c, vFollow, level = 2,
            dealHintFollowed = true,
            dealHintOverridden = false,
        )
        recordMatchLevelStats(c, match = true, us = 158, them = 148, level = 2, dealsInMatch = 7)

        assertEquals(2, c["contracts_partner"])
        assertEquals(2, c["contracts_partner_made"])
        assertEquals(1, c["hanging_deals"])
        assertEquals(1, c["hanging_won"])
        assertEquals(12, c["hanging_points_won"])
        assertEquals(1, c["big_deals_200"])
        assertEquals(1, c["declarations_cancelled_mine"])
        assertEquals(20, c["declaration_points_against"])
        assertEquals(1, c["hint_followed_deals"])
        assertEquals(1, c["hint_followed_deals_won"])
        assertEquals(1, c["hint_override_deals"])
        assertEquals(1, c["hint_override_deals_won"])
        assertEquals(158, c["match_pts_for"])
        assertEquals(148, c["match_pts_against"])
        assertEquals(7, c["match_deals_total"])
        assertEquals(1, c["close_matches"])
        assertEquals(1, c["close_matches_won"])

        val stats = Stats(m, emptyList())
        assertEquals(6, stats.partnerTricks())
        Lang.code = "en"
        assertEquals("63%", stats.shareRate(5, 8))
    }

    @Test
    fun cognitiveTimingSpeedAccuracyAndResilience() {
        val m = mutableMapOf<String, Int>()
        val c = Counters(m)

        // Forced single-card play measures reflex separately from choice decisions
        recordThinkTime(c, Phase.PLAY, legalCount = 1, trickIndex = 7, elapsedMs = 820L)
        // AFK pause (> 60s) is ignored
        recordThinkTime(c, Phase.PLAY, legalCount = 4, trickIndex = 1, elapsedMs = 95_000L)

        // Non-forced bid & play decisions across tempo buckets, choice load, and early/endgame
        recordThinkTime(c, Phase.BID, legalCount = 5, trickIndex = 0, elapsedMs = 3_200L)  // medium
        recordThinkTime(c, Phase.PLAY, legalCount = 5, trickIndex = 1, elapsedMs = 4_500L) // deep, complex, early
        recordThinkTime(c, Phase.PLAY, legalCount = 4, trickIndex = 2, elapsedMs = 2_500L) // medium, complex, early
        recordThinkTime(c, Phase.PLAY, legalCount = 2, trickIndex = 5, elapsedMs = 1_200L) // fast, simple, late
        recordThinkTime(c, Phase.PLAY, legalCount = 3, trickIndex = 6, elapsedMs = 1_100L) // fast, simple, late

        assertEquals(1, c["think_forced_count"])
        assertEquals(82, c["think_forced_cs"])
        assertEquals(5, c["think_total_count"])
        assertEquals(1250, c["think_total_cs"])
        assertEquals(450, c["think_longest_cs"])
        assertEquals(2, c["think_fast"])
        assertEquals(2, c["think_medium"])
        assertEquals(1, c["think_deep"])
        assertEquals(1, c["think_bid_count"])
        assertEquals(4, c["think_play_count"])
        assertEquals(2, c["think_simple_count"])
        assertEquals(2, c["think_complex_count"])
        assertEquals(2, c["think_early_count"])
        assertEquals(2, c["think_late_count"])

        // Deal 1: Lost fast deal -> sets last_deal_outcome = 2
        val lostDeal = sampleView(contract = 3, contractSeat = HUMAN, us = 0, them = 16, rawUs = 70, rawThem = 92)
        recordDealStats(c, lostDeal, level = 2, dealThinkCs = 600, dealThinkCount = 3) // avg 2.0s -> fast
        // Deal 2: Won deliberate deal after a loss -> bounce-back win!
        val wonDeal = sampleView(contract = 4, contractSeat = 2, us = 18, them = 4, rawUs = 132, rawThem = 30)
        recordDealStats(c, wonDeal, level = 2, dealThinkCs = 900, dealThinkCount = 3) // avg 3.0s -> deliberate
        // Deal 3: Won fast deal after a win -> momentum win!
        recordDealStats(c, wonDeal, level = 2, dealThinkCs = 450, dealThinkCount = 3) // avg 1.5s -> fast

        assertEquals(2, c["deals_fast"])
        assertEquals(1, c["deals_fast_won"])
        assertEquals(1, c["deals_deliberate"])
        assertEquals(1, c["deals_deliberate_won"])
        assertEquals(1, c["bounce_back_opps"])
        assertEquals(1, c["bounce_back_wins"])
        assertEquals(1, c["momentum_opps"])
        assertEquals(1, c["momentum_wins"])

        Lang.code = "en"
        val stats = Stats(m, emptyList())
        assertEquals("2.5s", stats.avgSeconds("think_total_cs", "think_total_count"))
        assertEquals("0.8s", stats.avgSeconds("think_forced_cs", "think_forced_count"))
        assertEquals("4.5s", stats.longestThink())
        assertEquals("Balanced Rhythm", stats.paceStyle())
        assertEquals("+2.4s", stats.secDelta("think_simple_cs", "think_simple_count", "think_complex_cs", "think_complex_count"))
        assertEquals("-2.4s", stats.secDelta("think_early_cs", "think_early_count", "think_late_cs", "think_late_count"))

        Lang.code = "bg"
        assertEquals("2,5 с", stats.avgSeconds("think_total_cs", "think_total_count"))
        assertEquals("Балансиран ритъм", stats.paceStyle())
    }
}
