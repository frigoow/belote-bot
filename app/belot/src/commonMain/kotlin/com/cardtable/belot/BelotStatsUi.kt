package com.cardtable.belot

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.cardtable.platform.Chip
import com.cardtable.platform.ChoiceChip
import com.cardtable.platform.Gold
import com.cardtable.platform.GoldBright
import com.cardtable.platform.Ink
import com.cardtable.platform.InkDim
import com.cardtable.platform.LocalAppTheme
import com.cardtable.platform.Panel
import com.cardtable.platform.StatCell
import com.cardtable.platform.StatLine
import com.cardtable.platform.Stats
import com.cardtable.platform.Suit
import com.cardtable.platform.formatFixed
import com.cardtable.platform.optInt
import com.cardtable.platform.optString
import com.cardtable.platform.suitSymbol
import com.cardtable.platform.suitTint
import com.cardtable.platform.tr
import kotlin.math.abs

private val WinGreen = Color(0xFF56C27D)
private val LossCoral = Color(0xFFE07A6E)
private val NeutralSlate = Color(0xFF8C97A8)

/** Compact Lobby summary card with 4 KPIs, win-rate bar, and recent form dots. */
@Composable
fun BelotStatsSummary(c: BelotController, open: () -> Unit) = Surface(
    modifier = Modifier.fillMaxWidth().widthIn(max = 480.dp).clickable(onClick = open),
    color = Panel,
    shape = RoundedCornerShape(14.dp),
    border = BorderStroke(1.dp, Color.White.copy(alpha = .12f)),
) {
    val s = c.stats
    Column(Modifier.padding(16.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(tr("YOUR RECORD", "ВАШИТЕ РЕЗУЛТАТИ"), color = InkDim, fontSize = 10.sp, letterSpacing = 1.sp, modifier = Modifier.weight(1f))
            Text(tr("All statistics ›", "Цялата статистика ›"), color = GoldBright, fontSize = 11.sp, fontWeight = FontWeight.SemiBold)
        }
        Spacer(Modifier.height(6.dp))
        if (s["hands"] == 0 && s["passed_deals"] == 0) {
            Text(tr("No deals played yet.", "Още няма изиграни раздавки."), color = Ink, fontSize = 13.sp)
        } else {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                StatCell(tr("Games", "Игри"), "${s["matches_won"]}–${s["matches_lost"]}")
                StatCell(tr("Deals won", "Спечелени"), s.rate("hands_won", "hands"))
                StatCell(tr("Net / deal", "Разлика"), s.netAvg("score_for", "score_against", "hands"))
                StatCell(tr("Contracts", "Игри"), s.rate("contracts_us_made", "contracts_us"))
            }
            if (s["hands"] > 0) {
                Spacer(Modifier.height(10.dp))
                WinRateBar(s.winRatio("hands_won", "hands"), WinGreen, heightDp = 5)
            }
            val form = recentFormOutcomes(s, c.recentDeals, limit = 8)
            if (form.isNotEmpty()) {
                Spacer(Modifier.height(8.dp))
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text(tr("Recent:", "Форма:"), color = InkDim, fontSize = 10.sp)
                    Spacer(Modifier.width(6.dp))
                    Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                        form.forEach { out -> FormPill(out, compact = true) }
                    }
                }
            }
        }
    }
}

/** Full Belot statistics screen with gauges, margin chart, contract/bot breakdowns, and recent history. */
@Composable
fun BelotStatsScreen(c: BelotController, back: () -> Unit) {
    val s = c.stats
    val deals = c.recentDeals
    var confirmReset by remember { mutableStateOf(false) }

    BoxWithConstraints(Modifier.fillMaxSize()) {
        val wide = maxWidth >= 700.dp
        val maxContentW = if (wide) 920.dp else 560.dp

        Column(
            Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 16.dp, vertical = 14.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Row(Modifier.widthIn(max = maxContentW).fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Text(tr("‹ Back", "‹ Назад"), color = GoldBright, fontSize = 15.sp, fontWeight = FontWeight.Bold,
                    modifier = Modifier.clickable(onClick = back).padding(8.dp))
                Spacer(Modifier.weight(1f))
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Text(c.profileName.uppercase(), color = GoldBright, fontWeight = FontWeight.ExtraBold, letterSpacing = 2.sp, fontSize = 15.sp)
                    if (LocalAppTheme.current.style == "mehana") {
                        Row(horizontalArrangement = Arrangement.spacedBy(3.dp)) {
                            listOf(Color(0xFFC0282C), Color(0xFFF8F0DF), Color(0xFF2E8B57), GoldBright, Color(0xFF2E8B57), Color(0xFFF8F0DF), Color(0xFFC0282C)).forEach { col ->
                                Text("◆", color = col, fontSize = 7.sp)
                            }
                        }
                    }
                }
                Spacer(Modifier.weight(1f))
                if (s["hands"] > 0 || s["passed_deals"] > 0) {
                    Surface(
                        modifier = Modifier.clickable { confirmReset = true },
                        shape = RoundedCornerShape(12.dp),
                        color = Color.White.copy(alpha = .08f),
                        border = BorderStroke(1.dp, Color.White.copy(alpha = .16f)),
                    ) {
                        Text(tr("Reset", "Нулирай"), color = InkDim, fontSize = 11.sp, fontWeight = FontWeight.SemiBold,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp))
                    }
                } else {
                    Spacer(Modifier.width(56.dp))
                }
            }

            if (s["hands"] == 0 && s["passed_deals"] == 0) {
                Spacer(Modifier.height(48.dp))
                Text(tr("No deals played yet.", "Още няма изиграни раздавки."), color = Ink, fontSize = 15.sp)
                Spacer(Modifier.height(6.dp))
                Text(tr("Finish a deal or a match to 151 to see your Belot analytics.", "Завършете раздавка или игра до 151, за да видите статистиката."), color = InkDim, fontSize = 12.sp, textAlign = TextAlign.Center)
                return@Column
            }

            if (wide) {
                Column(Modifier.widthIn(max = maxContentW).fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                            OverviewCard(s, deals)
                            ContractBreakdownCard(s)
                            BiddingDefenseCard(s)
                        }
                        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                            MarginChartCard(s, deals)
                            BotStrengthCard(s)
                            DeclarationsTricksCard(s)
                        }
                    }
                    RecentHistoryCard(s, deals, c.fourColor)
                }
            } else {
                Column(Modifier.widthIn(max = maxContentW).fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    OverviewCard(s, deals)
                    MarginChartCard(s, deals)
                    ContractBreakdownCard(s)
                    BotStrengthCard(s)
                    BiddingDefenseCard(s)
                    DeclarationsTricksCard(s)
                    RecentHistoryCard(s, deals, c.fourColor)
                }
            }
            Spacer(Modifier.height(20.dp))
        }
    }

    if (confirmReset) {
        AlertDialog(
            onDismissRequest = { confirmReset = false },
            confirmButton = {
                TextButton(onClick = { confirmReset = false; c.resetStats() }) {
                    Text(tr("Reset", "Нулирай"), color = LossCoral, fontWeight = FontWeight.Bold)
                }
            },
            dismissButton = { TextButton(onClick = { confirmReset = false }) { Text(tr("Cancel", "Отказ")) } },
            title = { Text(tr("Reset statistics?", "Нулиране на статистиката?")) },
            text = { Text(tr("All lifetime counters and history for ${c.profileName} will be cleared.", "Всички резултати и история за ${c.profileName} ще бъдат изтрити.")) },
        )
    }
}

@Composable
private fun StatsCard(title: String, modifier: Modifier = Modifier, content: @Composable ColumnScope.() -> Unit) = Surface(
    modifier = modifier.fillMaxWidth(),
    color = Panel,
    shape = RoundedCornerShape(16.dp),
    border = BorderStroke(1.dp, Gold.copy(alpha = .24f)),
) {
    Column(Modifier.padding(horizontal = 16.dp, vertical = 13.dp)) {
        Text(title.uppercase(), color = GoldBright, fontSize = 10.5.sp, fontWeight = FontWeight.ExtraBold, letterSpacing = 1.2.sp)
        Spacer(Modifier.height(8.dp))
        content()
    }
}

@Composable
private fun OverviewCard(s: Stats, deals: List<DealRecord>) = StatsCard(tr("Overview", "Общ преглед")) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceEvenly) {
        ArcGauge(
            ratio = s.winRatio("matches_won", "matches"),
            pctText = s.rate("matches_won", "matches"),
            label = tr("Games to 151", "Игри до 151"),
            sub = "${s["matches_won"]}–${s["matches_lost"]}",
            accent = GoldBright,
        )
        ArcGauge(
            ratio = s.winRatio("hands_won", "hands"),
            pctText = s.rate("hands_won", "hands"),
            label = tr("Deals won", "Раздавки"),
            sub = "${s["hands_won"]}–${s["hands_lost"]}",
            accent = WinGreen,
        )
    }
    Spacer(Modifier.height(12.dp))
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
        val net = s.netAvg("score_for", "score_against", "hands")
        val netColor = when {
            net.startsWith("+") -> WinGreen
            net.startsWith("-") -> LossCoral
            else -> GoldBright
        }
        KpiPill(tr("Pts / deal", "Т. / разд."), "${s.avg("score_for", "hands")}–${s.avg("score_against", "hands")}", GoldBright)
        KpiPill(tr("Net / deal", "Разлика"), net, netColor)
        KpiPill(tr("Streak", "Серия"), "${s["hand_streak"]} (${s["best_hand_streak"]})", GoldBright)
        KpiPill(tr("Hints / deal", "Подсказки"), s.ratioText("hints_used", "hands"), Ink)
    }
    val form = recentFormOutcomes(s, deals, limit = 10)
    if (form.isNotEmpty()) {
        Spacer(Modifier.height(10.dp))
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(tr("Recent form", "Последна форма"), color = InkDim, fontSize = 11.sp, modifier = Modifier.weight(1f))
            Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                form.forEach { FormPill(it, compact = false) }
            }
        }
    }
}

@Composable
private fun ArcGauge(ratio: Float, pctText: String, label: String, sub: String, accent: Color) {
    Column(horizontalAlignment = Alignment.CenterHorizontally) {
        Box(Modifier.size(92.dp), contentAlignment = Alignment.Center) {
            Canvas(Modifier.fillMaxSize().padding(6.dp)) {
                val stroke = Stroke(width = 8.dp.toPx(), cap = StrokeCap.Round)
                drawArc(
                    color = Color.White.copy(alpha = .12f),
                    startAngle = 135f,
                    sweepAngle = 270f,
                    useCenter = false,
                    style = stroke,
                )
                if (ratio > 0f) {
                    drawArc(
                        color = accent,
                        startAngle = 135f,
                        sweepAngle = 270f * ratio.coerceIn(0f, 1f),
                        useCenter = false,
                        style = stroke,
                    )
                }
            }
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Text(pctText, color = Ink, fontSize = 19.sp, fontWeight = FontWeight.ExtraBold)
                Text(sub, color = InkDim, fontSize = 10.sp)
            }
        }
        Spacer(Modifier.height(2.dp))
        Text(label, color = Ink, fontSize = 12.sp, fontWeight = FontWeight.Bold)
    }
}

@Composable
private fun KpiPill(label: String, value: String, valueColor: Color) = Column(horizontalAlignment = Alignment.CenterHorizontally) {
    Text(value, color = valueColor, fontSize = 14.sp, fontWeight = FontWeight.ExtraBold)
    Text(label, color = InkDim, fontSize = 10.sp)
}

@Composable
private fun FormPill(outcome: Int, compact: Boolean) {
    val (txt, bg, fg) = when {
        outcome > 0 -> Triple(tr("W", "П"), WinGreen.copy(alpha = .24f), WinGreen)
        outcome < 0 -> Triple(tr("L", "З"), LossCoral.copy(alpha = .24f), LossCoral)
        else -> Triple("=", NeutralSlate.copy(alpha = .24f), InkDim)
    }
    val sz = if (compact) 18.dp else 20.dp
    Surface(
        modifier = Modifier.size(sz),
        shape = RoundedCornerShape(5.dp),
        color = bg,
        border = BorderStroke(1.dp, fg.copy(alpha = .55f)),
    ) {
        Box(contentAlignment = Alignment.Center) {
            Text(txt, color = fg, fontSize = if (compact) 9.sp else 10.sp, fontWeight = FontWeight.ExtraBold)
        }
    }
}

@Composable
private fun WinRateBar(ratio: Float, color: Color, heightDp: Int = 7) {
    Box(Modifier.fillMaxWidth().height(heightDp.dp).clip(RoundedCornerShape(4.dp)).background(Color.White.copy(alpha = .10f))) {
        if (ratio > 0f) {
            Box(Modifier.fillMaxWidth(ratio.coerceIn(0f, 1f)).fillMaxHeight().clip(RoundedCornerShape(4.dp)).background(color))
        }
    }
}

@Composable
private fun MarginChartCard(s: Stats, deals: List<DealRecord>) {
    val dealMargins = deals.takeLast(20).map { it.us - it.them }
    val gameMargins = s.history.takeLast(20).map { h -> h.optInt("us") - h.optInt("them") }
    if (dealMargins.size < 2 && gameMargins.size < 2) return

    var showDeals by remember(dealMargins.size, gameMargins.size) { mutableStateOf(dealMargins.size >= 2) }
    val margins = if (showDeals && dealMargins.size >= 2) dealMargins else gameMargins
    val maxAbs = margins.maxOf { abs(it) }.coerceAtLeast(10)
    val avgMargin = margins.average()

    StatsCard(tr("Score Margin Trend", "Графика на разликата")) {
        if (dealMargins.size >= 2 && gameMargins.size >= 2) {
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                ChoiceChip(tr("Deals", "Раздавки"), showDeals) { showDeals = true }
                ChoiceChip(tr("Games", "Игри"), !showDeals) { showDeals = false }
            }
            Spacer(Modifier.height(8.dp))
        }
        Canvas(Modifier.fillMaxWidth().height(92.dp)) {
            val midY = size.height / 2f
            val count = margins.size
            val gap = 4.dp.toPx()
            val barW = ((size.width - gap * (count - 1)) / count.toFloat()).coerceIn(4.dp.toPx(), 22.dp.toPx())
            val totalW = barW * count + gap * (count - 1)
            val startX = (size.width - totalW) / 2f

            drawLine(
                color = Color.White.copy(alpha = .28f),
                start = Offset(0f, midY),
                end = Offset(size.width, midY),
                strokeWidth = 1.dp.toPx(),
                pathEffect = PathEffect.dashPathEffect(floatArrayOf(8f, 6f)),
            )

            val maxBarH = midY - 6.dp.toPx()
            margins.forEachIndexed { idx, m ->
                val x = startX + idx * (barW + gap)
                val frac = (abs(m).toFloat() / maxAbs.toFloat()).coerceIn(0f, 1f)
                val h = maxOf(3.dp.toPx(), maxBarH * frac)
                val col = when {
                    m > 0 -> WinGreen
                    m < 0 -> LossCoral
                    else -> NeutralSlate
                }
                val top = if (m >= 0) midY - h else midY
                drawRoundRect(
                    color = col,
                    topLeft = Offset(x, top),
                    size = Size(barW, h),
                    cornerRadius = CornerRadius(3.dp.toPx(), 3.dp.toPx()),
                )
            }
        }
        Spacer(Modifier.height(4.dp))
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            val avgSign = if (avgMargin > 0.049) "+" else ""
            Text(
                tr("Last ${margins.size}: avg $avgSign${formatFixed(avgMargin, 1)}", "Последни ${margins.size}: ср. $avgSign${formatFixed(avgMargin, 1)}"),
                color = InkDim, fontSize = 11.sp,
            )
            Text(
                tr("Best +${margins.max()} / Worst ${margins.min()}", "Макс +${margins.max()} / Мин ${margins.min()}"),
                color = InkDim, fontSize = 11.sp,
            )
        }
    }
}

@Composable
private fun ContractBreakdownCard(s: Stats) = StatsCard(tr("By Contract Type", "По вид игра")) {
    val kinds = listOf(
        Triple("suit", tr("Suit", "Боя"), GoldBright),
        Triple("at", tr("All trumps", "Всичко коз"), Color(0xFF7FD3C8)),
        Triple("nt", tr("No trumps", "Без коз"), Color(0xFFE9C38E)),
    )
    val anyDetailed = kinds.any { (k, _, _) -> s["contract_$k"] > 0 }
    if (!anyDetailed) {
        Text(tr("Play deals in this version to track contract types.", "Изиграйте раздавки, за да се отчете статистиката по вид игра."), color = InkDim, fontSize = 12.sp)
    } else {
        kinds.forEach { (k, label, col) ->
            val total = s["contract_$k"]
            val pct = s.rate("contract_${k}_won", "contract_$k")
            val ratio = s.winRatio("contract_${k}_won", "contract_$k")
            val avgFor = s.avg("contract_${k}_pts_for", "contract_$k")
            val avgAg = s.avg("contract_${k}_pts_against", "contract_$k")
            Column(Modifier.padding(vertical = 4.dp)) {
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text(label, color = Ink, fontSize = 13.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
                    Text("$total", color = InkDim, fontSize = 12.sp)
                    Spacer(Modifier.width(8.dp))
                    Text("$avgFor–$avgAg", color = InkDim, fontSize = 11.sp)
                    Spacer(Modifier.width(8.dp))
                    Text(pct, color = col, fontSize = 13.sp, fontWeight = FontWeight.ExtraBold, modifier = Modifier.widthIn(min = 38.dp), textAlign = TextAlign.End)
                }
                Spacer(Modifier.height(4.dp))
                WinRateBar(ratio, col)
            }
        }
        Spacer(Modifier.height(8.dp))
        Text(tr("TRUMP SUITS", "КОЗОВИ БОИ"), color = InkDim, fontSize = 10.sp, letterSpacing = 1.sp)
        Spacer(Modifier.height(6.dp))
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            for (suit in 0..3) {
                val count = s["suit_$suit"]
                val pct = s.rate("suit_${suit}_won", "suit_$suit")
                Surface(
                    modifier = Modifier.weight(1f),
                    shape = RoundedCornerShape(10.dp),
                    color = Color.Black.copy(alpha = .24f),
                    border = BorderStroke(1.dp, Color.White.copy(alpha = .10f)),
                ) {
                    Column(Modifier.padding(vertical = 7.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                        Text(suitSymbol(Suit.entries[suit]), color = suitTint(Suit.entries[suit], fourColor = true, onDark = true), fontSize = 16.sp, fontWeight = FontWeight.Bold)
                        Text(pct, color = Ink, fontSize = 13.sp, fontWeight = FontWeight.ExtraBold)
                        Text(tr("$count deals", "$count р."), color = InkDim, fontSize = 9.5.sp)
                    }
                }
            }
        }
    }
}

@Composable
private fun BotStrengthCard(s: Stats) = StatsCard(tr("By Bot Strength", "По сила на ботовете")) {
    val anyLevel = (0 until BOT_LEVELS).any { s["lvl_${it}_hands"] > 0 }
    if (!anyLevel) {
        Text(tr("Play deals in this version to track performance by bot strength.", "Изиграйте раздавки, за да видите резултатите по трудност."), color = InkDim, fontSize = 12.sp)
    } else {
        for (l in 0 until BOT_LEVELS) {
            val hands = s["lvl_${l}_hands"]
            val pct = s.rate("lvl_${l}_hands_won", "lvl_${l}_hands")
            val ratio = s.winRatio("lvl_${l}_hands_won", "lvl_${l}_hands")
            val net = s.netAvg("lvl_${l}_score_for", "lvl_${l}_score_against", "lvl_${l}_hands")
            val matches = s["lvl_${l}_matches"]
            val mWon = s["lvl_${l}_matches_won"]
            val matchText = if (matches > 0) "$mWon–${matches - mWon}" else "–"
            Column(Modifier.padding(vertical = 4.dp)) {
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text(levelLabel(l), color = Ink, fontSize = 13.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
                    Text(tr("G $matchText · ${hands}d", "И $matchText · ${hands}р"), color = InkDim, fontSize = 11.sp)
                    Spacer(Modifier.width(8.dp))
                    Text(net, color = if (net.startsWith("+")) WinGreen else if (net.startsWith("-")) LossCoral else InkDim, fontSize = 11.5.sp, fontWeight = FontWeight.Bold)
                    Spacer(Modifier.width(8.dp))
                    Text(pct, color = GoldBright, fontSize = 13.sp, fontWeight = FontWeight.ExtraBold, modifier = Modifier.widthIn(min = 38.dp), textAlign = TextAlign.End)
                }
                Spacer(Modifier.height(4.dp))
                WinRateBar(ratio, if (l == 2) GoldBright else if (l == 1) Color(0xFF7FD3C8) else WinGreen)
            }
        }
    }
}

@Composable
private fun BiddingDefenseCard(s: Stats) = StatsCard(tr("Bidding, Defense & Doubles", "Обявяване, защита и контри")) {
    BarStatRow(
        label = tr("Your team's contracts made", "Изкарани игри (отбор)"),
        detail = "${s["contracts_us_made"]} / ${s["contracts_us"]}",
        extra = s.rate("contracts_us_made", "contracts_us"),
        ratio = s.winRatio("contracts_us_made", "contracts_us"),
        color = WinGreen,
    )
    BarStatRow(
        label = tr("Contracts you bid made", "Ваши обявени игри"),
        detail = "${s["contracts_mine_made"]} / ${s["contracts_mine"]}",
        extra = s.rate("contracts_mine_made", "contracts_mine"),
        ratio = s.winRatio("contracts_mine_made", "contracts_mine"),
        color = GoldBright,
    )
    BarStatRow(
        label = tr("Opponents' contracts set", "Вкарани игри на противниците"),
        detail = "${s["contracts_them_set"]} / ${s["contracts_them"]}",
        extra = s.rate("contracts_them_set", "contracts_them"),
        ratio = s.winRatio("contracts_them_set", "contracts_them"),
        color = Color(0xFF7FD3C8),
    )
    Spacer(Modifier.height(4.dp))
    StatLine(tr("Your team inside / tied", "Вътре / висящи (наш отбор)"), "${s["contracts_us_inside"]} / ${s["contracts_us_tied"]}")
    StatLine(tr("Doubled deals won (×2 / ×4)", "Спечелени с контра (×2 / ×4)"), "${s["doubled_won"]} / ${s["doubled_hands"]}", s.rate("doubled_won", "doubled_hands"))
    if (s["redoubled_hands"] > 0) {
        StatLine(tr("  …redoubled (×4) won", "  …с реконтра (×4)"), "${s["redoubled_won"]} / ${s["redoubled_hands"]}", s.rate("redoubled_won", "redoubled_hands"))
    }
    StatLine(tr("Your Kontra / Rekontra calls won", "Ваши контри / реконтри"), "${s["my_doubles_won"]} / ${s["my_doubles"]}", s.rate("my_doubles_won", "my_doubles"))
    StatLine(tr("Passed-out deals", "Пасирани раздавки"), "${s["passed_deals"]}")
}

@Composable
private fun BarStatRow(label: String, detail: String, extra: String, ratio: Float, color: Color) {
    Column(Modifier.padding(vertical = 4.dp)) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(label, color = Ink, fontSize = 12.5.sp, modifier = Modifier.weight(1f))
            Text(detail, color = InkDim, fontSize = 11.5.sp)
            Spacer(Modifier.width(8.dp))
            Text(extra, color = color, fontSize = 12.5.sp, fontWeight = FontWeight.ExtraBold, modifier = Modifier.widthIn(min = 38.dp), textAlign = TextAlign.End)
        }
        Spacer(Modifier.height(3.dp))
        WinRateBar(ratio, color, heightDp = 6)
    }
}

@Composable
private fun DeclarationsTricksCard(s: Stats) = StatsCard(tr("Declarations, Tricks & Records", "Комбинации, ръце и рекорди")) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        DeclBadge(tr("Belot", "Белот"), s["belots_mine"], Modifier.weight(1f))
        DeclBadge(tr("Tierce", "Терца"), s["tierces_mine"], Modifier.weight(1f))
        DeclBadge(tr("Quarte", "Кварта"), s["quartes_mine"], Modifier.weight(1f))
        DeclBadge(tr("Quinte", "Квинта"), s["quintes_mine"], Modifier.weight(1f))
        DeclBadge(tr("Carré", "Каре"), s["carres_mine"], Modifier.weight(1f))
    }
    Spacer(Modifier.height(6.dp))
    StatLine(tr("Your declaration points", "Ваши точки от обявявания"), "${s["declarations_mine"]}", "${s["declaration_points_mine"]} " + tr("pts", "т."))
    StatLine(tr("Team Belots – Opponents", "Отборни белоти – Противници"), "${s["belots_team"]} – ${s["belots_them"]}")
    val totalTricks = s["tricks_us"] + s["tricks_them"]
    val tricksRatio = if (totalTricks > 0) s["tricks_us"].toFloat() / totalTricks.toFloat() else 0f
    val tricksPct = if (totalTricks > 0) "${formatFixed(tricksRatio * 100.0, 0)}%" else "–"
    BarStatRow(
        label = tr("Tricks won (team)", "Взети ръце (отбор)"),
        detail = "${s["tricks_us"]} / $totalTricks",
        extra = tricksPct,
        ratio = tricksRatio,
        color = GoldBright,
    )
    val lastTotal = s["last_tricks_us"] + s["last_tricks_them"]
    val lastRatio = if (lastTotal > 0) s["last_tricks_us"].toFloat() / lastTotal.toFloat() else 0f
    val lastPct = if (lastTotal > 0) "${formatFixed(lastRatio * 100.0, 0)}%" else "–"
    BarStatRow(
        label = tr("Last trick (+10) won", "Последна ръка (+10)"),
        detail = "${s["last_tricks_us"]} / $lastTotal",
        extra = lastPct,
        ratio = lastRatio,
        color = WinGreen,
    )
    StatLine(tr("Capots (for – against)", "Капо (за – срещу)"), "${s["capots_for"]} – ${s["capots_against"]}")
    StatLine(tr("Best deal (game / raw pts)", "Най-силна раздавка (игр. / сурови)"), "${s["best_deal_points"]} / ${s["best_deal_raw"]}")
    StatLine(tr("Best match margin", "Най-голяма разлика в игра"), "${s["best_match_margin"]}")
    StatLine(tr("Best streaks (games / deals)", "Рекорд серии (игри / раздавки)"), "${s["best_match_streak"]} / ${s["best_hand_streak"]}")
}

@Composable
private fun DeclBadge(name: String, count: Int, modifier: Modifier) = Surface(
    modifier = modifier,
    shape = RoundedCornerShape(10.dp),
    color = Color.Black.copy(alpha = .24f),
    border = BorderStroke(1.dp, Gold.copy(alpha = .25f)),
) {
    Column(Modifier.padding(vertical = 6.dp, horizontal = 2.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        Text("$count", color = GoldBright, fontSize = 14.sp, fontWeight = FontWeight.ExtraBold)
        Text(name, color = InkDim, fontSize = 9.5.sp, maxLines = 1)
    }
}

@Composable
private fun RecentHistoryCard(s: Stats, deals: List<DealRecord>, fourColor: Boolean) {
    if (deals.isEmpty() && s.history.isEmpty()) return
    var showDeals by remember(deals.size, s.history.size) { mutableStateOf(deals.isNotEmpty()) }

    StatsCard(tr("Recent History", "Последни резултати")) {
        if (deals.isNotEmpty() && s.history.isNotEmpty()) {
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                ChoiceChip(tr("Deals (${deals.size})", "Раздавки (${deals.size})"), showDeals) { showDeals = true }
                ChoiceChip(tr("Games (${s.history.size})", "Игри (${s.history.size})"), !showDeals) { showDeals = false }
            }
            Spacer(Modifier.height(8.dp))
        }
        if (showDeals && deals.isNotEmpty()) {
            deals.reversed().take(15).forEach { d ->
                val won = d.us > d.them
                val scoreColor = when {
                    won -> WinGreen
                    d.us < d.them -> LossCoral
                    else -> GoldBright
                }
                Row(Modifier.fillMaxWidth().padding(vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                    val trump = trumpSuitOf(d.contract)
                    val cColor = if (trump != null) suitTint(Suit.entries[trump], fourColor, onDark = true) else GoldBright
                    Chip(contractLabel(d.contract, d.doubling), cColor)
                    Spacer(Modifier.width(8.dp))
                    Column(Modifier.weight(1f)) {
                        val who = when {
                            d.myContract -> tr("You bid", "Вие обявихте")
                            d.ourContract -> tr("Partner bid", "Партньор обяви")
                            else -> tr("Opponents bid", "Противници")
                        }
                        val tags = buildList {
                            add(who)
                            if (d.inside) add(tr("inside", "вътре"))
                            if (d.capot) add(tr("capot", "капо"))
                            if (d.belotUs) add(tr("belot", "белот"))
                        }.joinToString(" · ")
                        Text(tags, color = Ink, fontSize = 12.sp)
                        Text(tr("Raw ${d.rawUs}–${d.rawThem} · ${d.tricksUs}/8 tricks", "Сурови ${d.rawUs}–${d.rawThem} · ${d.tricksUs}/8 ръце"), color = InkDim, fontSize = 10.sp)
                    }
                    Text("${d.us}–${d.them}", color = scoreColor, fontSize = 14.sp, fontWeight = FontWeight.ExtraBold)
                }
            }
        } else {
            s.history.takeLast(15).reversed().forEach { h ->
                val us = h.optInt("us")
                val them = h.optInt("them")
                val match = h.optString("mode") == "match"
                val outcome = when {
                    us > them -> tr("won", "победа")
                    us < them -> tr("lost", "загуба")
                    else -> tr("tied", "равно")
                }
                StatLine(
                    if (match) tr("Game to 151", "Игра до 151") else tr("Single deal", "Една раздавка"),
                    "$us – $them",
                    outcome,
                )
            }
        }
    }
}

private fun recentFormOutcomes(s: Stats, deals: List<DealRecord>, limit: Int): List<Int> {
    if (deals.isNotEmpty()) {
        return deals.takeLast(limit).map { d -> d.us.compareTo(d.them) }
    }
    return s.history.takeLast(limit).map { h -> h.optInt("us").compareTo(h.optInt("them")) }
}
