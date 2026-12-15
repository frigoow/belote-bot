package com.cardtable.belot

import com.cardtable.platform.Counters
import com.cardtable.platform.JsonFiles
import com.cardtable.platform.Stats
import com.cardtable.platform.Storage
import com.cardtable.platform.formatFixed
import com.cardtable.platform.optArray
import com.cardtable.platform.optBoolean
import com.cardtable.platform.optInt
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put

/** One settled deal recorded for recent-deal history and margin charts. */
data class DealRecord(
    val contract: Int,
    val doubling: Int,
    val ourContract: Boolean,
    val myContract: Boolean,
    val us: Int,
    val them: Int,
    val rawUs: Int,
    val rawThem: Int,
    val capot: Boolean,
    val inside: Boolean,
    val tied: Boolean,
    val tricksUs: Int,
    val level: Int,
    val belotUs: Boolean,
)

/** Per-profile store of the most recent Belot deals (capped at [MAX_DEALS]). */
class RecentDealsStore(private val storage: Storage, profileId: String) {
    private val files = JsonFiles(storage)
    private val name = fileName(profileId)

    fun load(): List<DealRecord> {
        val root = files.read(name) ?: return emptyList()
        val arr = root.optArray("deals") ?: return emptyList()
        return arr.mapNotNull { elem ->
            val o = elem as? JsonObject ?: return@mapNotNull null
            val contract = o.optInt("c")
            if (contract !in 1..6) return@mapNotNull null
            DealRecord(
                contract = contract,
                doubling = o.optInt("d"),
                ourContract = o.optBoolean("our"),
                myContract = o.optBoolean("mine"),
                us = o.optInt("us"),
                them = o.optInt("them"),
                rawUs = o.optInt("rus"),
                rawThem = o.optInt("rthem"),
                capot = o.optBoolean("cap"),
                inside = o.optBoolean("ins"),
                tied = o.optBoolean("tie"),
                tricksUs = o.optInt("tr"),
                level = o.optInt("lvl"),
                belotUs = o.optBoolean("bel"),
            )
        }
    }

    fun append(record: DealRecord): List<DealRecord> {
        val updated = (load() + record).takeLast(MAX_DEALS)
        write(updated)
        return updated
    }

    fun clear() {
        storage.delete(name)
    }

    private fun write(deals: List<DealRecord>) {
        runCatching {
            val arr = JsonArray(deals.map { d ->
                buildJsonObject {
                    put("c", d.contract)
                    put("d", d.doubling)
                    put("our", d.ourContract)
                    put("mine", d.myContract)
                    put("us", d.us)
                    put("them", d.them)
                    put("rus", d.rawUs)
                    put("rthem", d.rawThem)
                    put("cap", d.capot)
                    put("ins", d.inside)
                    put("tie", d.tied)
                    put("tr", d.tricksUs)
                    put("lvl", d.level)
                    put("bel", d.belotUs)
                }
            })
            files.write(name, buildJsonObject { put("deals", arr) })
        }
    }

    companion object {
        const val MAX_DEALS = 30
        fun fileName(profileId: String) = "belot_deals_$profileId.json"
    }
}

/** Updates all Belot lifetime counters for one finished deal [v] played at bot [level]. */
fun recordDealStats(c: Counters, v: BelotView, level: Int) {
    if (v.contract == 0) {
        c.add("passed_deals")
        return
    }
    val r = v.result ?: return
    val us = r.points[0]
    val them = r.points[1]
    val rawUs = r.raw[0]
    val rawThem = r.raw[1]
    val ourContract = teamOf(v.contractSeat) == 0
    val inside = if (ourContract) (us == 0 && them > 0 && rawUs < rawThem) else (them == 0 && us > 0 && rawThem < rawUs)
    val tied = rawUs == rawThem

    // Core counters (preserving existing keys for backwards compatibility)
    c.add("hands")
    if (us > them) c.add("hands_won")
    if (us < them) c.add("hands_lost")
    c.add("score_for", us)
    c.add("score_against", them)
    c.add("points_for", rawUs)
    c.add("points_against", rawThem)

    if (ourContract) {
        c.add("contracts_us")
        if (us > 0) c.add("contracts_us_made")
        if (inside) c.add("contracts_us_inside")
        if (tied) c.add("contracts_us_tied")
    } else {
        c.add("contracts_them")
        if (inside) c.add("contracts_them_set")
    }
    if (v.contractSeat == HUMAN) {
        c.add("contracts_mine")
        if (us > 0) c.add("contracts_mine_made")
        if (inside) c.add("contracts_mine_inside")
    }

    if (r.capot) {
        if (us > them) c.add("capots_for") else if (them > us) c.add("capots_against")
    }
    c.streak("hand_streak", "best_hand_streak", us > them)

    // Contract kind breakdown (suit / nt / at) & individual trump suit
    val kind = when (v.contract) {
        in 1..4 -> "suit"
        5 -> "nt"
        else -> "at"
    }
    c.add("contract_$kind")
    if (us > them) c.add("contract_${kind}_won")
    c.add("contract_${kind}_pts_for", us)
    c.add("contract_${kind}_pts_against", them)
    if (v.contract in 1..4) {
        val suit = v.contract - 1
        c.add("suit_$suit")
        if (us > them) c.add("suit_${suit}_won")
    }

    // Bot strength breakdown
    val lvl = level.coerceIn(0, BOT_LEVELS - 1)
    c.add("lvl_${lvl}_hands")
    if (us > them) c.add("lvl_${lvl}_hands_won")
    c.add("lvl_${lvl}_score_for", us)
    c.add("lvl_${lvl}_score_against", them)

    // Doubles & redoubles
    if (v.doubling > 0) {
        c.add("doubled_hands")
        if (us > them) c.add("doubled_won")
    }
    if (v.doubling == 2) {
        c.add("redoubled_hands")
        if (us > them) c.add("redoubled_won")
    }
    if (v.log.any { it is LogEntry.Bid && it.seat == HUMAN && it.bid >= 7 }) {
        c.add("my_doubles")
        if (us > them) c.add("my_doubles_won")
    }

    // Declarations & Belot breakdown
    r.declared.filter { it.scored == 1 }.forEach { d ->
        val pts = declarationValue(d.type)
        if (teamOf(d.seat) == 0) {
            c.add("declarations_team")
            c.add("declaration_points_team", pts)
            if (d.type == 1) c.add("belots_team")
        } else if (d.type == 1) {
            c.add("belots_them")
        }
        if (d.seat == HUMAN) {
            c.add("declarations_mine")
            c.add("declaration_points_mine", pts)
            when (d.type) {
                1 -> c.add("belots_mine")
                2 -> c.add("tierces_mine")
                3 -> c.add("quartes_mine")
                in 4..7 -> c.add("quintes_mine")
                in 8..10 -> c.add("carres_mine")
            }
        }
    }

    // Tricks & last trick (+10)
    val tricksUs = v.winners.count { teamOf(it) == 0 }
    val tricksThem = v.winners.count { teamOf(it) == 1 }
    val tricksMine = v.winners.count { it == HUMAN }
    c.add("tricks_us", tricksUs)
    c.add("tricks_them", tricksThem)
    c.add("tricks_mine", tricksMine)
    when (v.winners.lastOrNull()?.let { teamOf(it) }) {
        0 -> c.add("last_tricks_us")
        1 -> c.add("last_tricks_them")
    }

    // Personal bests
    c.max("best_deal_points", us)
    c.max("best_deal_raw", rawUs)
}

/** Builds a compact [DealRecord] for recent-deals history, or null for passed-out deals. */
fun buildDealRecord(v: BelotView, level: Int): DealRecord? {
    if (v.contract !in 1..6) return null
    val r = v.result ?: return null
    val us = r.points[0]
    val them = r.points[1]
    val rawUs = r.raw[0]
    val rawThem = r.raw[1]
    val ourContract = teamOf(v.contractSeat) == 0
    val inside = if (ourContract) (us == 0 && them > 0 && rawUs < rawThem) else (them == 0 && us > 0 && rawThem < rawUs)
    return DealRecord(
        contract = v.contract,
        doubling = v.doubling,
        ourContract = ourContract,
        myContract = v.contractSeat == HUMAN,
        us = us,
        them = them,
        rawUs = rawUs,
        rawThem = rawThem,
        capot = r.capot,
        inside = inside,
        tied = rawUs == rawThem,
        tricksUs = v.winners.count { teamOf(it) == 0 },
        level = level.coerceIn(0, BOT_LEVELS - 1),
        belotUs = r.declared.any { it.scored == 1 && it.type == 1 && teamOf(it.seat) == 0 },
    )
}

/** Updates per-difficulty match counters when a match to 151 concludes. */
fun recordMatchLevelStats(c: Counters, match: Boolean, us: Int, them: Int, level: Int) {
    if (!match) return
    val lvl = level.coerceIn(0, BOT_LEVELS - 1)
    c.add("lvl_${lvl}_matches")
    if (us > them) c.add("lvl_${lvl}_matches_won")
}

fun Stats.winRatio(won: String, of: String): Float {
    val total = get(of)
    return if (total <= 0) 0f else (get(won).toFloat() / total.toFloat()).coerceIn(0f, 1f)
}

fun Stats.netAvg(forKey: String, againstKey: String, of: String): String {
    val total = get(of)
    if (total <= 0) return "–"
    val diff = (get(forKey) - get(againstKey)).toDouble() / total.toDouble()
    val formatted = formatFixed(diff, 1)
    return if (diff > 0.049) "+$formatted" else formatted
}

fun Stats.ratioText(num: String, den: String, decimals: Int = 1): String {
    val d = get(den)
    return if (d <= 0) "–" else formatFixed(get(num).toDouble() / d.toDouble(), decimals)
}
