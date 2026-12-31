package com.cardtable.belot

import com.cardtable.platform.Counters
import com.cardtable.platform.JsonFiles
import com.cardtable.platform.Stats
import com.cardtable.platform.Storage
import com.cardtable.platform.formatFixed
import com.cardtable.platform.optArray
import com.cardtable.platform.optBoolean
import com.cardtable.platform.optInt
import com.cardtable.platform.tr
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
fun recordDealStats(
    c: Counters,
    v: BelotView,
    level: Int,
    hangingBefore: Int = 0,
    dealHintFollowed: Boolean = false,
    dealHintOverridden: Boolean = false,
    dealThinkCs: Int = 0,
    dealThinkCount: Int = 0,
) {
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
    } else if (ourContract) {
        c.add("contracts_partner")
        if (us > 0) c.add("contracts_partner_made")
        if (inside) c.add("contracts_partner_inside")
    }

    if (hangingBefore > 0) {
        c.add("hanging_deals")
        if (us > them) {
            c.add("hanging_won")
            c.add("hanging_points_won", hangingBefore)
        }
    }
    if (rawUs >= 200) c.add("big_deals_200")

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
    r.declared.forEach { d ->
        if (d.scored == 1) {
            val pts = declarationValue(d.type)
            if (teamOf(d.seat) == 0) {
                c.add("declarations_team")
                c.add("declaration_points_team", pts)
                if (d.type == 1) c.add("belots_team")
            } else {
                c.add("declaration_points_against", pts)
                if (d.type == 1) c.add("belots_them")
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
        } else if (d.seat == HUMAN && d.type >= 2) {
            c.add("declarations_cancelled_mine")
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

    // Personal bests & hint deal outcomes
    c.max("best_deal_points", us)
    c.max("best_deal_raw", rawUs)
    if (dealHintOverridden) {
        c.add("hint_override_deals")
        if (us > them) c.add("hint_override_deals_won")
    } else if (dealHintFollowed) {
        c.add("hint_followed_deals")
        if (us > them) c.add("hint_followed_deals_won")
    }

    // Speed-accuracy tradeoff (fast < 2.5s/move vs deliberate >= 2.5s/move)
    if (dealThinkCount > 0) {
        val avgDealCs = dealThinkCs.toDouble() / dealThinkCount.toDouble()
        if (avgDealCs < 250.0) {
            c.add("deals_fast")
            if (us > them) c.add("deals_fast_won")
        } else {
            c.add("deals_deliberate")
            if (us > them) c.add("deals_deliberate_won")
        }
    }

    // Psychological resilience (bounce-back after a loss vs momentum after a win)
    when (c["last_deal_outcome"]) {
        2 -> {
            c.add("bounce_back_opps")
            if (us > them) c.add("bounce_back_wins")
        }
        1 -> {
            c.add("momentum_opps")
            if (us > them) c.add("momentum_wins")
        }
    }
    c.map["last_deal_outcome"] = when {
        us > them -> 1
        us < them -> 2
        else -> 0
    }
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

/** Updates per-difficulty and match-summary counters when a match to 151 concludes. */
fun recordMatchLevelStats(c: Counters, match: Boolean, us: Int, them: Int, level: Int, dealsInMatch: Int = 0) {
    if (!match) return
    val lvl = level.coerceIn(0, BOT_LEVELS - 1)
    c.add("lvl_${lvl}_matches")
    if (us > them) c.add("lvl_${lvl}_matches_won")
    c.add("match_pts_for", us)
    c.add("match_pts_against", them)
    if (dealsInMatch > 0) c.add("match_deals_total", dealsInMatch)
    if (kotlin.math.abs(us - them) <= 15) {
        c.add("close_matches")
        if (us > them) c.add("close_matches_won")
    }
}

/** Records a non-forced human decision in bidding or card play. */
fun recordHumanDecision(c: Counters, phase: Phase) {
    when (phase) {
        Phase.BID -> c.add("human_decisions_bid")
        Phase.PLAY -> c.add("human_decisions_play")
        else -> Unit
    }
}

/**
 * Records whether the player followed or overrode an active [hint] on [phase],
 * and tracks the expected game-point gap when overridden.
 */
fun recordHintDecision(c: Counters, phase: Phase, hint: Hint, chosenAction: Int) {
    val normalized = if (chosenAction >= ACTION_PLAY_NO_BELOT) chosenAction - ACTION_PLAY_NO_BELOT else chosenAction
    val followed = normalized == hint.pick
    c.add("hints_resolved")
    when (phase) {
        Phase.BID -> c.add("hints_bid")
        Phase.PLAY -> c.add("hints_play")
        else -> Unit
    }
    if (followed) {
        c.add("hints_followed")
        when (phase) {
            Phase.BID -> c.add("hints_bid_followed")
            Phase.PLAY -> c.add("hints_play_followed")
            else -> Unit
        }
    } else {
        c.add("hints_overridden")
        when (phase) {
            Phase.BID -> c.add("hints_bid_overridden")
            Phase.PLAY -> c.add("hints_play_overridden")
            else -> Unit
        }
        val pickVal = hint.values[hint.pick]
        val chosenVal = hint.values[normalized]
        if (pickVal != null && chosenVal != null) {
            val gapTenths = kotlin.math.round((pickVal - chosenVal) * 10.0).toInt().coerceAtLeast(0)
            c.add("hint_override_loss_tenths", gapTenths)
            c.add("hint_override_loss_samples")
            if (gapTenths <= 5) c.add("hints_override_close") else c.add("hints_override_bold")
        }
    }
}

/** Upper bound for a single turn's reaction/think time (longer turns are treated as AFK pauses). */
const val MAX_THINK_MS = 60_000L

/**
 * Records reaction and decision timing for a human move in [phase].
 * Forced single-card plays measure simple reflex time separately from multi-option decisions
 * so choice load (Hick's law) and early-vs-endgame pace stay unskewed.
 */
fun recordThinkTime(
    c: Counters,
    phase: Phase,
    legalCount: Int,
    trickIndex: Int,
    elapsedMs: Long,
) {
    if (elapsedMs < 0L || elapsedMs > MAX_THINK_MS) return
    val cs = ((elapsedMs + 5L) / 10L).toInt()
    if (phase == Phase.PLAY && legalCount == 1) {
        c.add("think_forced_cs", cs)
        c.add("think_forced_count")
        return
    }
    if (legalCount <= 1 || (phase != Phase.BID && phase != Phase.PLAY)) return

    c.add("think_total_cs", cs)
    c.add("think_total_count")
    c.max("think_longest_cs", cs)

    when {
        elapsedMs < 1_500L -> c.add("think_fast")
        elapsedMs <= 4_000L -> c.add("think_medium")
        else -> c.add("think_deep")
    }

    if (phase == Phase.BID) {
        c.add("think_bid_cs", cs)
        c.add("think_bid_count")
    } else {
        c.add("think_play_cs", cs)
        c.add("think_play_count")
        if (legalCount <= 3) {
            c.add("think_simple_cs", cs)
            c.add("think_simple_count")
        } else {
            c.add("think_complex_cs", cs)
            c.add("think_complex_count")
        }
        if (trickIndex < 4) {
            c.add("think_early_cs", cs)
            c.add("think_early_count")
        } else {
            c.add("think_late_cs", cs)
            c.add("think_late_count")
        }
    }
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

fun Stats.partnerTricks(): Int = (get("tricks_us") - get("tricks_mine")).coerceAtLeast(0)

fun Stats.shareRate(part: Int, total: Int): String =
    if (total <= 0) "–" else "${formatFixed(part * 100.0 / total.toDouble(), 0)}%"

fun Stats.hintOverrideAvgLoss(): String {
    val n = get("hint_override_loss_samples")
    return if (n <= 0) "–" else formatFixed(get("hint_override_loss_tenths") / (10.0 * n), 1)
}

fun Stats.hintsDecisionRate(): String {
    val total = get("human_decisions_bid") + get("human_decisions_play")
    return if (total <= 0) "–" else shareRate(get("hints_resolved"), total)
}

fun Stats.avgSecRaw(csKey: String, countKey: String): Double? {
    val n = get(countKey)
    return if (n <= 0) null else get(csKey) / (100.0 * n)
}

fun Stats.avgSeconds(csKey: String, countKey: String): String {
    val sec = avgSecRaw(csKey, countKey) ?: return "–"
    return "${formatFixed(sec, 1)}${tr("s", " с")}"
}

fun Stats.secDelta(fromCs: String, fromCount: String, toCs: String, toCount: String): String {
    val a = avgSecRaw(fromCs, fromCount) ?: return "–"
    val b = avgSecRaw(toCs, toCount) ?: return "–"
    val d = b - a
    val formatted = formatFixed(d, 1)
    val sign = if (d > 0.049) "+" else ""
    return "$sign$formatted${tr("s", " с")}"
}

fun Stats.longestThink(): String {
    val cs = get("think_longest_cs")
    return if (cs <= 0) "–" else "${formatFixed(cs / 100.0, 1)}${tr("s", " с")}"
}

fun Stats.paceStyle(): String? {
    if (get("think_total_count") < 5) return null
    val avg = avgSecRaw("think_total_cs", "think_total_count") ?: return null
    return when {
        avg < 1.8 -> tr("Quick Instinct", "Бърз инстинкт")
        avg <= 3.5 -> tr("Balanced Rhythm", "Балансиран ритъм")
        else -> tr("Deep Analyst", "Дълбок анализ")
    }
}
