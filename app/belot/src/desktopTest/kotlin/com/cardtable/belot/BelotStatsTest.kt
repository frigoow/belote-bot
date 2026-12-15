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
}
