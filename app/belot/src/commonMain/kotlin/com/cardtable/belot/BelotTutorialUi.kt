package com.cardtable.belot

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.wrapContentSize
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.DpOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.zIndex
import com.cardtable.platform.BubbleColumn
import com.cardtable.platform.CardBack
import com.cardtable.platform.CardFace
import com.cardtable.platform.CardRed
import com.cardtable.platform.Chip
import com.cardtable.platform.ChoiceChip
import com.cardtable.platform.DealerBadge
import com.cardtable.platform.Felt0
import com.cardtable.platform.Felt1
import com.cardtable.platform.FeltTable
import com.cardtable.platform.FloatingPrompt
import com.cardtable.platform.Gold
import com.cardtable.platform.GoldBright
import com.cardtable.platform.Ink
import com.cardtable.platform.InkDim
import com.cardtable.platform.LocalAppTheme
import com.cardtable.platform.MehanaDecor
import com.cardtable.platform.Panel
import com.cardtable.platform.SpeechBubble
import com.cardtable.platform.Suit
import com.cardtable.platform.TableDecor
import com.cardtable.platform.Tail
import com.cardtable.platform.Wood
import com.cardtable.platform.glideMs
import com.cardtable.platform.suitSymbol
import com.cardtable.platform.suitTint
import com.cardtable.platform.tr
import kotlin.math.cos
import kotlin.math.roundToInt

private val PositiveBg = Color(0xFF143824)
private val PositiveBorder = Color(0xFF56C27D)
private val PositiveInk = Color(0xFFCFF7DB)
private val WarnBg = Color(0xFF3E1818)
private val WarnBorder = Color(0xFFE07A6E)
private val WarnInk = Color(0xFFFFD8D2)

private enum class TutSide { BOTTOM, RIGHT, TOP, LEFT }

private fun tutSideOf(seat: Int, clockwise: Boolean) = when (seat) {
    0 -> TutSide.BOTTOM
    2 -> TutSide.TOP
    1 -> if (clockwise) TutSide.LEFT else TutSide.RIGHT
    else -> if (clockwise) TutSide.RIGHT else TutSide.LEFT
}

private fun tutSeatOn(side: TutSide, clockwise: Boolean) = (0..3).first { tutSideOf(it, clockwise) == side }

private fun tutSeatLabel(seat: Int): String = when (seat) {
    0 -> tr("You", "Вие")
    1 -> tr("East", "Изток")
    2 -> tr("Partner", "Партньор")
    else -> tr("West", "Запад")
}

private class TutSizes(val handW: Dp, val trickW: Dp, val seatCardW: Dp, val compactSeats: Boolean) {
    val handH get() = handW * 1.45f
    val trickH get() = trickW * 1.45f
}

/**
 * Full bilingual interactive Belot tutorial screen, rendered on the same felt
 * table, cards, bubbles, and prompts as the real game.
 */
@Composable
fun TutorialScreen(
    c: BelotController,
    onClose: () -> Unit,
    onStartGame: (match: Boolean) -> Unit,
    initialStep: Int = 0,
) {
    val state = remember { TutorialState(initialStep) }
    TutorialScreenContent(c, state, onClose, onStartGame)
}

@Composable
fun TutorialScreenContent(
    c: BelotController,
    state: TutorialState,
    onClose: () -> Unit,
    onStartGame: (match: Boolean) -> Unit,
) {
    val step = state.step
    BoxWithConstraints(Modifier.fillMaxSize()) {
        val landscape = maxWidth > maxHeight
        if (landscape) {
            val panelW = 286.dp
            val leftW = maxWidth - panelW
            val hasHand = state.currentHand.isNotEmpty()
            val handW = minOf(112.dp, maxHeight * .25f / 1.45f, (leftW - 24.dp) / 5.7f)
            val tableH = if (hasHand) maxHeight - handW * 1.45f - 28.dp else maxHeight - 12.dp
            val trickW = minOf(handW * .80f, (tableH - 92.dp) / 2f / 1.45f).coerceAtLeast(44.dp)
            val sizes = TutSizes(handW, trickW, trickW * .52f, compactSeats = true)
            Row(Modifier.fillMaxSize()) {
                Column(Modifier.width(leftW).fillMaxHeight()) {
                    TutorialTable(c, state, step, sizes, onStartGame, Modifier.fillMaxWidth().weight(1f).padding(vertical = 6.dp))
                    if (hasHand) {
                        TutorialHand(c, state, sizes, leftW, Modifier.fillMaxWidth().padding(bottom = 4.dp))
                    }
                }
                TutorialSidePanel(c, state, step, onClose, Modifier.width(panelW).fillMaxHeight())
            }
        } else {
            val compact = maxWidth < 390.dp || maxHeight < 720.dp
            val hasHand = state.currentHand.isNotEmpty()
            val handW = minOf(74.dp, (maxWidth - 24.dp) / 5.7f)
            val trickW = if (compact) 48.dp else 56.dp
            val sizes = TutSizes(handW, trickW, trickW * .52f, compactSeats = true)
            val fullW = maxWidth
            Column(Modifier.fillMaxSize()) {
                TutorialTopBar(c, state, step, onClose)
                TutorialProgressBar(state)
                TutorialTable(c, state, step, sizes, onStartGame, Modifier.fillMaxWidth().weight(1f).padding(top = 4.dp, bottom = 4.dp))
                CoachCard(state, step, Modifier.fillMaxWidth().padding(horizontal = 10.dp, vertical = 2.dp), maxTextH = if (compact) 115.dp else 150.dp)
                if (hasHand) {
                    TutorialHand(c, state, sizes, fullW, Modifier.fillMaxWidth().padding(bottom = 6.dp))
                } else {
                    Spacer(Modifier.height(8.dp))
                }
            }
        }
    }
}

@Composable
private fun TutorialTopBar(
    c: BelotController,
    state: TutorialState,
    step: TutorialStep,
    onClose: () -> Unit,
) = Surface(
    modifier = Modifier.fillMaxWidth(),
    color = Color(0xB8000000),
    border = BorderStroke(1.dp, Color.White.copy(alpha = .08f)),
) {
    Row(
        Modifier.fillMaxWidth().padding(horizontal = 10.dp, vertical = 7.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Surface(
            modifier = Modifier.height(34.dp).clickable(onClick = onClose),
            shape = RoundedCornerShape(17.dp),
            color = Color.White.copy(alpha = .08f),
            border = BorderStroke(1.dp, Color.White.copy(alpha = .18f)),
        ) {
            Row(Modifier.padding(horizontal = 10.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(tr("‹ Back", "‹ Назад"), color = GoldBright, fontSize = 13.sp, fontWeight = FontWeight.Bold)
            }
        }
        Spacer(Modifier.width(8.dp))
        Box(Modifier.weight(1f)) {
            ChapterPickerPill(state, step)
        }
        Spacer(Modifier.width(6.dp))
        if (state.currentContract > 0) {
            TutorialContractPill(c, state.currentContract, state.currentDoubling)
            Spacer(Modifier.width(6.dp))
        }
        LanguageToggleChip(c)
    }
}

@Composable
private fun TutorialProgressBar(state: TutorialState) {
    val frac = (state.stepIndex + 1).toFloat() / state.totalSteps.toFloat()
    Box(Modifier.fillMaxWidth().height(3.dp).background(Color.Black.copy(alpha = .45f))) {
        Box(Modifier.fillMaxWidth(frac).height(3.dp).background(GoldBright))
    }
}

@Composable
private fun ChapterPickerPill(state: TutorialState, step: TutorialStep) {
    var expanded by remember { mutableStateOf(false) }
    Box {
        Surface(
            modifier = Modifier.height(34.dp).clickable { expanded = true },
            shape = RoundedCornerShape(17.dp),
            color = Gold.copy(alpha = .16f),
            border = BorderStroke(1.dp, Gold.copy(alpha = .6f)),
        ) {
            Row(Modifier.padding(horizontal = 10.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(
                    "${step.chapter.number}/7 · ${step.chapter.title()} ▾",
                    color = GoldBright,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Bold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
        DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            TutorialChapter.entries.forEach { ch ->
                val done = state.isChapterCompleted(ch)
                val current = ch == step.chapter
                DropdownMenuItem(
                    text = {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text(
                                if (done) "✓ " else if (current) "▶ " else "${ch.number}. ",
                                color = if (done) PositiveBorder else GoldBright,
                                fontWeight = FontWeight.Bold,
                            )
                            Text(
                                ch.title(),
                                fontWeight = if (current) FontWeight.Bold else FontWeight.Normal,
                            )
                        }
                    },
                    onClick = {
                        expanded = false
                        state.jumpToChapter(ch)
                    },
                )
            }
        }
    }
}

@Composable
private fun LanguageToggleChip(c: BelotController) = ChoiceChip(
    label = if (c.english) "БГ" else "EN",
    selected = false,
    onClick = { c.chooseEnglish(!c.english) },
)

@Composable
private fun TutorialContractPill(c: BelotController, contract: Int, doubling: Int) {
    val trump = trumpSuitOf(contract)
    val label = when {
        trump != null -> suitSymbol(Suit.entries[trump])
        contract == 5 -> tr("NT", "БК")
        else -> tr("AT", "ВК")
    } + when (doubling) {
        1 -> " ×2"
        2 -> " ×4"
        else -> ""
    }
    Surface(
        shape = RoundedCornerShape(12.dp),
        color = Color(0xFFFFFDF6),
        border = BorderStroke(1.5.dp, Gold),
    ) {
        Text(
            label,
            color = if (trump != null) suitTint(Suit.entries[trump], c.fourColor) else Wood,
            fontSize = 13.sp,
            fontWeight = FontWeight.ExtraBold,
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
        )
    }
}

@Composable
private fun TutorialSidePanel(
    c: BelotController,
    state: TutorialState,
    step: TutorialStep,
    onClose: () -> Unit,
    modifier: Modifier,
) = Surface(
    modifier = modifier,
    color = Color(0xB8000000),
    border = BorderStroke(1.dp, Color.White.copy(alpha = .08f)),
) {
    Column(Modifier.fillMaxSize().padding(10.dp)) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Surface(
                modifier = Modifier.height(32.dp).clickable(onClick = onClose),
                shape = RoundedCornerShape(16.dp),
                color = Color.White.copy(alpha = .08f),
                border = BorderStroke(1.dp, Color.White.copy(alpha = .18f)),
            ) {
                Box(Modifier.padding(horizontal = 10.dp), contentAlignment = Alignment.Center) {
                    Text(tr("‹ Back", "‹ Назад"), color = GoldBright, fontSize = 12.sp, fontWeight = FontWeight.Bold)
                }
            }
            Spacer(Modifier.weight(1f))
            if (state.currentContract > 0) {
                TutorialContractPill(c, state.currentContract, state.currentDoubling)
                Spacer(Modifier.width(6.dp))
            }
            LanguageToggleChip(c)
        }
        Spacer(Modifier.height(6.dp))
        ChapterPickerPill(state, step)
        Spacer(Modifier.height(6.dp))
        TutorialProgressBar(state)
        Spacer(Modifier.height(8.dp))
        CoachCard(
            state = state,
            step = step,
            modifier = Modifier.fillMaxWidth().weight(1f),
            maxTextH = 1000.dp,
        )
    }
}

@Composable
private fun CoachCard(
    state: TutorialState,
    step: TutorialStep,
    modifier: Modifier,
    maxTextH: Dp,
) = Surface(
    modifier = modifier,
    shape = RoundedCornerShape(16.dp),
    color = Panel,
    border = BorderStroke(1.2.dp, Gold.copy(alpha = .45f)),
) {
    Column(Modifier.padding(horizontal = 12.dp, vertical = 9.dp)) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            if (LocalAppTheme.current.style == "mehana") {
                ShevitsaMotif(compact = true)
                Spacer(Modifier.width(6.dp))
            }
            Text(
                step.title(),
                color = GoldBright,
                fontSize = 14.sp,
                fontWeight = FontWeight.ExtraBold,
                modifier = Modifier.weight(1f),
            )
            Spacer(Modifier.width(6.dp))
            Text(
                "${state.stepIndex + 1} / ${state.totalSteps}",
                color = InkDim,
                fontSize = 11.sp,
                fontWeight = FontWeight.Bold,
            )
        }
        Spacer(Modifier.height(4.dp))
        Column(Modifier.heightIn(max = maxTextH).verticalScroll(rememberScrollState())) {
            Text(step.body(), color = Ink, fontSize = 12.5.sp, lineHeight = 16.5.sp)
            if (state.feedback.isNotEmpty()) {
                Spacer(Modifier.height(6.dp))
                Surface(
                    shape = RoundedCornerShape(10.dp),
                    color = if (state.feedbackPositive) PositiveBg else WarnBg,
                    border = BorderStroke(1.dp, if (state.feedbackPositive) PositiveBorder else WarnBorder),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text(
                        state.feedback,
                        color = if (state.feedbackPositive) PositiveInk else WarnInk,
                        fontSize = 12.sp,
                        lineHeight = 15.5.sp,
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                    )
                }
            }
        }
        Spacer(Modifier.height(8.dp))
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Surface(
                modifier = Modifier.height(34.dp).then(if (state.canGoPrev) Modifier.clickable(onClick = state::prev) else Modifier),
                shape = RoundedCornerShape(17.dp),
                color = Color.White.copy(alpha = if (state.canGoPrev) .12f else .04f),
                border = BorderStroke(1.dp, Color.White.copy(alpha = if (state.canGoPrev) .24f else .08f)),
            ) {
                Box(Modifier.padding(horizontal = 12.dp), contentAlignment = Alignment.Center) {
                    Text(tr("‹ Prev", "‹ Назад"), color = if (state.canGoPrev) Ink else InkDim.copy(alpha = .4f), fontSize = 12.sp, fontWeight = FontWeight.Bold)
                }
            }
            val showHintBtn = step.action !is TutorialAction.InfoOnly && !state.completed
            if (showHintBtn) {
                Surface(
                    modifier = Modifier.height(34.dp).clickable(onClick = state::toggleHint),
                    shape = RoundedCornerShape(17.dp),
                    color = if (state.hintShown) Gold.copy(alpha = .24f) else Color.White.copy(alpha = .10f),
                    border = BorderStroke(1.dp, Gold.copy(alpha = if (state.hintShown) .9f else .55f)),
                ) {
                    Box(Modifier.padding(horizontal = 12.dp), contentAlignment = Alignment.Center) {
                        Text(tr("Hint", "Подсказка"), color = GoldBright, fontSize = 12.sp, fontWeight = FontWeight.Bold)
                    }
                }
            }
            Spacer(Modifier.weight(1f))
            if (state.stepIndex < state.totalSteps - 1) {
                val ready = state.canGoNext
                Button(
                    onClick = state::next,
                    enabled = ready,
                    modifier = Modifier.height(34.dp),
                    shape = RoundedCornerShape(17.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = GoldBright,
                        contentColor = Wood,
                        disabledContainerColor = Color.White.copy(alpha = .08f),
                        disabledContentColor = InkDim.copy(alpha = .45f),
                    ),
                    contentPadding = PaddingValues(horizontal = 16.dp, vertical = 0.dp),
                ) {
                    Text(tr("Next ›", "Напред ›"), fontSize = 13.sp, fontWeight = FontWeight.ExtraBold)
                }
            } else {
                Surface(
                    modifier = Modifier.height(34.dp).clickable(onClick = state::restart),
                    shape = RoundedCornerShape(17.dp),
                    color = Gold.copy(alpha = .18f),
                    border = BorderStroke(1.dp, GoldBright),
                ) {
                    Box(Modifier.padding(horizontal = 12.dp), contentAlignment = Alignment.Center) {
                        Text(tr("Replay", "Отначало"), color = GoldBright, fontSize = 12.sp, fontWeight = FontWeight.Bold)
                    }
                }
            }
        }
    }
}

@Composable
private fun TutorialTable(
    c: BelotController,
    state: TutorialState,
    step: TutorialStep,
    sizes: TutSizes,
    onStartGame: (match: Boolean) -> Unit,
    modifier: Modifier,
) {
    FeltTable(modifier) {
        val style = LocalAppTheme.current.style
        if (style == "cafe") TableDecor(state.cheers)
        if (style == "mehana") MehanaDecor(state.cheers)

        val fullPageAid = step.visualAid in setOf(
            VisualAid.TABLE_OVERVIEW,
            VisualAid.BID_LADDER,
            VisualAid.DECLARATIONS_TABLE,
            VisualAid.SCORING_SUMMARY,
            VisualAid.PRACTICE_COMPLETE,
        )

        if (fullPageAid) {
            TutorialReferenceCard(c, state, step, onStartGame, Modifier.align(Alignment.Center).padding(12.dp))
            return@FeltTable
        }

        // Seats: Partner (2), Left, Right (omitted during Quiz cards so the prompt sits unobstructed)
        if (step.action !is TutorialAction.Quiz) {
            val leftSeat = tutSeatOn(TutSide.LEFT, c.clockwise)
            val rightSeat = tutSeatOn(TutSide.RIGHT, c.clockwise)
            TutSeat(c, state, step, 2, Modifier.align(Alignment.TopCenter).offset(y = 10.dp).zIndex(2f), sizes)
            TutSeat(c, state, step, leftSeat, Modifier.align(Alignment.CenterStart).offset(x = 4.dp).zIndex(2f), sizes)
            TutSeat(c, state, step, rightSeat, Modifier.align(Alignment.CenterEnd).offset(x = (-4).dp).zIndex(2f), sizes)
        }

        // Optional compact trump order reminder on Step 1.2 (placed at bottom-center, away from Partner)
        if (step.visualAid == VisualAid.TRUMP_VS_PLAIN_ORDER) {
            Surface(
                modifier = Modifier.align(Alignment.BottomCenter).padding(horizontal = 16.dp, vertical = 12.dp).zIndex(1f),
                shape = RoundedCornerShape(10.dp),
                color = Color.Black.copy(alpha = .66f),
                border = BorderStroke(1.dp, Gold.copy(alpha = .55f)),
            ) {
                Text(
                    tr("Trump: J(20) 9(14) A(11) 10 K Q 8 7", "Коз: J(20) 9(14) A(11) 10 K Q 8 7"),
                    color = GoldBright,
                    fontSize = 10.sp,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier.padding(horizontal = 9.dp, vertical = 4.dp),
                )
            }
        }

        // Player's own speech bubbles (bottom-left)
        val myBubbles = state.currentBubbles[HUMAN].orEmpty().map { it() }
        if (myBubbles.isNotEmpty() && state.pendingBelotCard == null) {
            val myBubbleX = if (style == "cafe" || style == "mehana") 64.dp else 10.dp
            BubbleColumn(Modifier.align(Alignment.BottomStart).offset(x = myBubbleX, y = (-8).dp).zIndex(2f)) {
                myBubbles.forEachIndexed { i, b ->
                    SpeechBubble(
                        b.text,
                        tutBubbleColor(c, b),
                        if (i == myBubbles.lastIndex) Tail.BottomStart else null,
                    )
                }
            }
        }

        // Card points counter badge in bottom-right when points are tracked
        if (step.cardPtsUs > 0 || step.cardPtsThem > 0) {
            Surface(
                modifier = Modifier.align(Alignment.BottomEnd).padding(end = 10.dp, bottom = 8.dp),
                shape = RoundedCornerShape(10.dp),
                color = Color.Black.copy(alpha = .52f),
                border = BorderStroke(1.dp, Color.White.copy(alpha = .14f)),
            ) {
                Text(
                    tr("Pts ${step.cardPtsUs}–${step.cardPtsThem}", "Точки ${step.cardPtsUs}–${step.cardPtsThem}"),
                    color = Ink,
                    fontSize = 10.sp,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier.padding(horizontal = 7.dp, vertical = 3.dp),
                )
            }
        }

        // Trick cards
        val seatH = 64.dp
        val seatW = 64.dp
        val dv = minOf(sizes.trickH * .54f, maxHeight / 2 - seatH - 8.dp - sizes.trickH / 2).coerceAtLeast(sizes.trickH * .28f)
        val dh = minOf(sizes.trickW * 1.02f + 4.dp, maxWidth / 2 - seatW - 10.dp - sizes.trickW / 2).coerceAtLeast(sizes.trickW * .6f)
        val seatAt = mapOf(
            TutSide.TOP to DpOffset(0.dp, -(maxHeight / 2 - 28.dp)),
            TutSide.LEFT to DpOffset(-(maxWidth / 2 - 28.dp), 0.dp),
            TutSide.RIGHT to DpOffset(maxWidth / 2 - 28.dp, 0.dp),
            TutSide.BOTTOM to DpOffset(0.dp, maxHeight / 2 + 54.dp),
        )
        val home = mapOf(
            TutSide.TOP to DpOffset(0.dp, -dv),
            TutSide.LEFT to DpOffset(-dh, 0.dp),
            TutSide.RIGHT to DpOffset(dh, 0.dp),
            TutSide.BOTTOM to DpOffset(0.dp, dv),
        )
        state.playedTrickCards.zip(state.playedTrickSeats).forEach { (card, seat) ->
            val h = home.getValue(tutSideOf(seat, c.clockwise))
            TutTrickCard(c, card, seat, Modifier.align(Alignment.Center).offset(x = h.x, y = h.y), sizes, h, seatAt)
        }

        // Interactive table prompts
        Box(
            Modifier.align(if (step.action is TutorialAction.Quiz) Alignment.Center else Alignment.BottomCenter)
                .offset(y = if (step.action is TutorialAction.Quiz) 0.dp else (-6).dp)
                .widthIn(max = maxWidth - 16.dp)
                .zIndex(3f),
        ) {
            when (val act = step.action) {
                is TutorialAction.MakeBid if !state.completed && state.pendingBelotCard == null ->
                    TutorialBidPrompt(c, state, act)
                is TutorialAction.MakeDeclaration if !state.completed && state.pendingBelotCard == null ->
                    TutorialDeclarePrompt(c, state, act)
                is TutorialAction.Quiz if state.pendingBelotCard == null ->
                    TutorialQuizPrompt(state, act)
                else -> if (state.pendingBelotCard != null) TutorialBelotPrompt(state)
            }
        }
    }
}

@Composable
private fun tutBubbleColor(c: BelotController, b: Bubble): Color = when {
    b.suit != null -> suitTint(Suit.entries[b.suit], c.fourColor)
    b.loud -> CardRed
    else -> Wood
}

@Composable
private fun TutSeat(
    c: BelotController,
    state: TutorialState,
    step: TutorialStep,
    seat: Int,
    modifier: Modifier,
    sizes: TutSizes,
) {
    val said = state.currentBubbles[seat].orEmpty().map { it() }
    val count = state.currentHandCounts[seat]
    Box(modifier) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Box {
                Surface(
                    modifier = Modifier.size(32.dp),
                    shape = CircleShape,
                    color = if (seat == 2) Gold.copy(alpha = .24f) else Felt1,
                    border = BorderStroke(1.dp, if (seat == 2) GoldBright else Color.White.copy(alpha = .22f)),
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Text(
                            tutSeatLabel(seat).first().toString(),
                            color = if (seat == 2) GoldBright else Ink,
                            fontWeight = FontWeight.Bold,
                            fontSize = 13.sp,
                        )
                    }
                }
                if (seat == step.dealer) {
                    DealerBadge(Modifier.align(Alignment.BottomEnd).offset(x = 5.dp, y = 4.dp))
                }
                if (said.isNotEmpty()) {
                    val (anchor, tail, grow) = when (tutSideOf(seat, c.clockwise)) {
                        TutSide.LEFT -> Triple(Modifier.align(Alignment.TopCenter).offset(x = (-14).dp, y = (-6).dp), Tail.BottomStart, Alignment.BottomStart)
                        TutSide.RIGHT -> Triple(Modifier.align(Alignment.TopCenter).offset(x = 14.dp, y = (-6).dp), Tail.BottomEnd, Alignment.BottomEnd)
                        else -> Triple(Modifier.align(Alignment.CenterEnd).offset(x = 10.dp), Tail.Start, Alignment.CenterStart)
                    }
                    Box(anchor.size(0.dp).wrapContentSize(grow, unbounded = true)) {
                        BubbleColumn(horizontalAlignment = if (tail == Tail.BottomEnd) Alignment.End else Alignment.Start) {
                            said.forEachIndexed { i, b ->
                                SpeechBubble(b.text, tutBubbleColor(c, b), if (tail == Tail.Start || i == said.lastIndex) tail else null)
                            }
                        }
                    }
                }
            }
            Text(
                tutSeatLabel(seat) + if (seat == step.first) " · 1" else "",
                color = if (seat == state.currentContractSeat && state.currentContract > 0) GoldBright else Ink,
                fontSize = 11.sp,
                fontWeight = FontWeight.SemiBold,
            )
            if (count > 0) {
                if (sizes.compactSeats) {
                    Text(tr("$count cards", "$count карти"), color = InkDim, fontSize = 8.sp)
                } else {
                    CardBack(Modifier, sizes.seatCardW, sizes.seatCardW * 1.45f)
                }
            }
        }
    }
}

@Composable
private fun TutTrickCard(
    c: BelotController,
    card: Int,
    seat: Int,
    modifier: Modifier,
    sizes: TutSizes,
    home: DpOffset,
    seatAt: Map<TutSide, DpOffset>,
) {
    key(card) {
        val animate = c.animations
        val from = seatAt.getValue(tutSideOf(seat, c.clockwise))
        val enter = remember { Animatable(if (animate) 0f else 1f) }
        LaunchedEffect(Unit) { enter.animateTo(1f, tween(glideMs(280, from, home, max = 500), easing = FastOutSlowInEasing)) }
        val side = tutSideOf(seat, c.clockwise)
        val spin = if (side == TutSide.LEFT || side == TutSide.TOP) -1f else 1f
        CardFace(
            card = card,
            fourColor = c.fourColor,
            modifier = modifier.graphicsLayer {
                val p = enter.value
                translationX = ((from.x - home.x) * (1 - p)).toPx()
                translationY = ((from.y - home.y) * (1 - p)).toPx()
                rotationZ = (1 - p) * 14f * spin
                val sc = .84f + .16f * p
                scaleX = sc; scaleY = sc
                alpha = .4f + .6f * p
            },
            width = sizes.trickW,
            height = sizes.trickH,
        )
    }
}

@Composable
private fun TutorialHand(
    c: BelotController,
    state: TutorialState,
    sizes: TutSizes,
    available: Dp,
    modifier: Modifier,
) = Column(modifier, horizontalAlignment = Alignment.CenterHorizontally) {
    val cards = state.currentHand
    val playAct = state.step.action as? TutorialAction.PlayCard
    val playing = playAct != null && !state.completed && state.pendingBelotCard == null
    val bestCard = if (playing && state.hintShown) playAct.best else null
    val w = sizes.handW; val h = sizes.handH
    val gap = w * .14f
    val suits = cards.zipWithNext().count { (a, b) -> suitOf(a) != suitOf(b) }
    val per = if (cards.size > 1) minOf(3.5f, 22f / (cards.size - 1)) else 0f
    val lean = h * kotlin.math.sin(per * (cards.size - 1) / 2f * kotlin.math.PI.toFloat() / 180f)
    val stepX = minOf(w * .78f, (available - 20.dp - lean * 2 - w - gap * suits) / maxOf(1, cards.size - 1))
    val total = w + stepX * (cards.size - 1).coerceAtLeast(0) + gap * suits
    val radius = h.value * 1.6f
    val pulse = rememberInfiniteTransition(label = "tutHint")
    val beat by pulse.animateFloat(0f, 1f, infiniteRepeatable(tween(900, easing = FastOutSlowInEasing), RepeatMode.Reverse), label = "tutBeat")
    val slide = if (c.animations) tween<Dp>(240, easing = FastOutSlowInEasing) else snap()
    val turn = if (c.animations) tween<Float>(240, easing = FastOutSlowInEasing) else snap()
    Box(Modifier.fillMaxWidth().height(h + 24.dp)) {
        var x = -total / 2 + w / 2
        cards.forEachIndexed { index, card ->
            key(card) {
                if (index > 0 && suitOf(cards[index - 1]) != suitOf(card)) x += gap
                val angle = (index - (cards.size - 1) / 2f) * per
                val drop = (radius * (1 - cos(angle.toDouble() * kotlin.math.PI / 180))).toFloat().dp
                val best = bestCard == card
                val lift = (if (playing) (-10).dp else 0.dp) + (if (best) (-14).dp else 0.dp)
                val ax = animateDpAsState(x, slide, label = "tutX")
                val ay = animateDpAsState(lift + drop - 10.dp, slide, label = "tutY")
                val aAngle = animateFloatAsState(angle, turn, label = "tutAngle")
                Box(
                    Modifier.align(Alignment.BottomCenter)
                        .offset { androidx.compose.ui.unit.IntOffset(ax.value.roundToPx(), ay.value.roundToPx()) }
                        .graphicsLayer { rotationZ = aAngle.value; transformOrigin = TransformOrigin(0.5f, 1f) }
                        .then(if (best) Modifier.zIndex(1f) else Modifier),
                ) {
                    CardFace(
                        card = card,
                        fourColor = c.fourColor,
                        modifier = if (best) Modifier.graphicsLayer { val k = 1f + .035f * beat; scaleX = k; scaleY = k } else Modifier,
                        width = w,
                        height = h,
                        enabled = true,
                        recommended = best,
                        glow = playing,
                        onClick = if (playing) ({ state.onCardTap(card) }) else null,
                    )
                }
                x += stepX
            }
        }
    }
}

@Composable
private fun TutorialBidPrompt(c: BelotController, state: TutorialState, act: TutorialAction.MakeBid) = FloatingPrompt(
    tr("YOUR BID", "ВАШАТА ОБЯВА"),
    "",
) {
    @Composable
    fun bidButton(bid: Int, label: String, color: Color) {
        val ok = bid in act.legalBids
        val best = state.hintShown && act.best == bid
        Surface(
            modifier = Modifier.height(36.dp).widthIn(min = 40.dp).then(if (ok) Modifier.clickable { state.onBidTap(bid) } else Modifier),
            shape = RoundedCornerShape(10.dp),
            color = if (ok) Color(0xFFFFFDF6) else Color.White.copy(alpha = .12f),
            border = BorderStroke(if (best) 3.dp else 1.dp, if (best) GoldBright else Gold.copy(alpha = if (ok) 1f else .3f)),
            shadowElevation = if (ok) 3.dp else 0.dp,
        ) {
            Box(Modifier.padding(horizontal = 8.dp), contentAlignment = Alignment.Center) {
                Text(
                    label,
                    color = if (ok) color else InkDim.copy(alpha = .5f),
                    fontSize = if (label.length <= 2) 19.sp else 13.sp,
                    fontWeight = FontWeight.Bold,
                    maxLines = 1,
                )
            }
        }
    }
    Row(horizontalArrangement = Arrangement.spacedBy(5.dp)) {
        for (s in 0..3) bidButton(s + 1, suitSymbol(Suit.entries[s]), suitTint(Suit.entries[s], c.fourColor))
        bidButton(5, tr("NT", "БК"), Wood)
        bidButton(6, tr("AT", "ВК"), Wood)
    }
    Spacer(Modifier.height(6.dp))
    Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
        if (7 in act.legalBids) bidButton(7, tr("Double", "Контра"), CardRed)
        if (8 in act.legalBids) bidButton(8, tr("Redouble", "Реконтра"), CardRed)
        Button(
            onClick = { state.onBidTap(0) },
            modifier = Modifier.height(36.dp),
            contentPadding = PaddingValues(horizontal = 18.dp, vertical = 4.dp),
            colors = ButtonDefaults.buttonColors(containerColor = Gold, contentColor = Wood),
            border = if (state.hintShown && act.best == 0) BorderStroke(3.dp, GoldBright) else null,
        ) { Text(tr("Pass", "Пас"), fontWeight = FontWeight.Bold) }
    }
}

@Composable
private fun TutorialDeclarePrompt(c: BelotController, state: TutorialState, act: TutorialAction.MakeDeclaration) {
    var chosen by remember(state.stepIndex) { mutableStateOf((1 shl act.offered.size) - 1) }
    FloatingPrompt(tr("DECLARE", "ОБЯВЕТЕ"), tr("Tap to toggle a combination", "Докоснете за включване/изключване")) {
        act.offered.forEachIndexed { i, o ->
            val on = chosen and (1 shl i) != 0
            Row(Modifier.clickable { chosen = chosen xor (1 shl i) }.padding(vertical = 3.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(if (on) "☑" else "☐", color = GoldBright, fontSize = 18.sp)
                Spacer(Modifier.width(6.dp))
                Text("${declarationName(o.type)} · ${declarationValue(o.type)}", color = Ink, fontSize = 13.sp, fontWeight = FontWeight.Bold)
                Spacer(Modifier.width(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy((-12).dp)) {
                    o.cards.forEach { card -> CardFace(card, c.fourColor, Modifier, 26.dp, 38.dp, small = true) }
                }
            }
        }
        Spacer(Modifier.height(6.dp))
        Button(
            onClick = { state.onDeclareSubmit(chosen) },
            colors = ButtonDefaults.buttonColors(containerColor = GoldBright, contentColor = Wood),
            border = if (state.hintShown) BorderStroke(2.dp, Ink) else null,
            contentPadding = PaddingValues(horizontal = 18.dp, vertical = 8.dp),
        ) {
            Text(
                if (chosen == 0) tr("Declare nothing", "Без обявяване") else tr("Declare", "Обяви"),
                fontWeight = FontWeight.Bold,
                maxLines = 1,
                softWrap = false,
            )
        }
    }
}

@Composable
private fun TutorialBelotPrompt(state: TutorialState) = FloatingPrompt(
    tr("BELOT?", "БЕЛОТ?"),
    tr("Declare Belot (20 pts) with this card?", "Обявявате ли Белот (20 точки) с тази карта?"),
) {
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Button(
            onClick = { state.onConfirmBelot(true) },
            colors = ButtonDefaults.buttonColors(containerColor = GoldBright, contentColor = Wood),
            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp),
        ) {
            Text(tr("Belot (+20)", "Белот (+20)"), fontWeight = FontWeight.Bold, maxLines = 1, softWrap = false)
        }
        Button(
            onClick = { state.onConfirmBelot(false) },
            colors = ButtonDefaults.buttonColors(containerColor = Color.White.copy(alpha = .14f), contentColor = Ink),
            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp),
        ) {
            Text(tr("No belot", "Без белот"), maxLines = 1, softWrap = false)
        }
    }
    Spacer(Modifier.height(6.dp))
    Button(
        onClick = state::onCancelBelot,
        colors = ButtonDefaults.buttonColors(containerColor = Color.White.copy(alpha = .08f), contentColor = InkDim),
        border = BorderStroke(1.dp, Color.White.copy(alpha = .18f)),
        contentPadding = PaddingValues(horizontal = 20.dp, vertical = 6.dp),
    ) {
        Text(tr("Cancel", "Отказ"), maxLines = 1, softWrap = false)
    }
}

@Composable
private fun TutorialQuizPrompt(state: TutorialState, act: TutorialAction.Quiz) = FloatingPrompt(
    tr("CHOOSE THE SCORE", "ИЗБЕРЕТЕ РЕЗУЛТАТА"),
    tr("Contract: ♠ Spades · Raw: Us 74 – Them 88", "Игра: ♠ Пика · Точки: Ние 74 – Вие 88"),
) {
    Column(Modifier.widthIn(max = 310.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        act.options.forEach { opt ->
            val picked = state.selectedQuizId == opt.id
            val hinted = state.hintShown && opt.correct
            val bg = when {
                picked && opt.correct -> PositiveBg
                picked && !opt.correct -> WarnBg
                else -> Color.White.copy(alpha = .10f)
            }
            val border = when {
                picked && opt.correct -> PositiveBorder
                picked && !opt.correct -> WarnBorder
                hinted -> GoldBright
                else -> Gold.copy(alpha = .45f)
            }
            Surface(
                modifier = Modifier.fillMaxWidth().clickable { state.onQuizSelect(opt.id) },
                shape = RoundedCornerShape(12.dp),
                color = bg,
                border = BorderStroke(if (hinted || picked) 2.dp else 1.dp, border),
            ) {
                Text(
                    opt.label(),
                    color = Ink,
                    fontSize = 13.sp,
                    fontWeight = FontWeight.Bold,
                    textAlign = TextAlign.Center,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 9.dp),
                )
            }
        }
    }
}

// ---------------------------------------------------------------- reference visual aids ----

@Composable
private fun TutorialReferenceCard(
    c: BelotController,
    state: TutorialState,
    step: TutorialStep,
    onStartGame: (match: Boolean) -> Unit,
    modifier: Modifier,
) {
    Surface(
        modifier = modifier.widthIn(max = 420.dp),
        shape = RoundedCornerShape(20.dp),
        color = Color.Transparent,
        border = BorderStroke(1.5.dp, Gold.copy(alpha = .75f)),
        shadowElevation = 10.dp,
    ) {
        Column(
            Modifier
                .background(Brush.verticalGradient(listOf(Felt1.copy(alpha = .94f), Felt0.copy(alpha = .96f))))
                .verticalScroll(rememberScrollState())
                .padding(16.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            when (step.visualAid) {
                VisualAid.TABLE_OVERVIEW -> TableOverviewAid()
                VisualAid.BID_LADDER -> BidLadderAid(c)
                VisualAid.DECLARATIONS_TABLE -> DeclarationsAid(c)
                VisualAid.SCORING_SUMMARY -> ScoringAid()
                VisualAid.PRACTICE_COMPLETE -> PracticeCompleteAid(state, onStartGame)
                else -> Unit
            }
        }
    }
}

@Composable
private fun ShevitsaMotif(compact: Boolean = false) {
    val colors = if (compact) listOf(Color(0xFFC0282C), GoldBright, Color(0xFF2E8B57))
    else listOf(Color(0xFFC0282C), Color(0xFFF8F0DF), Color(0xFF2E8B57), GoldBright, Color(0xFF2E8B57), Color(0xFFF8F0DF), Color(0xFFC0282C))
    Row(horizontalArrangement = Arrangement.spacedBy(if (compact) 2.dp else 4.dp), verticalAlignment = Alignment.CenterVertically) {
        colors.forEach { c -> Text("◆", color = c, fontSize = if (compact) 8.sp else 9.sp) }
    }
}

@Composable
private fun AidHeader(text: String) {
    Text(text, color = GoldBright, fontSize = 14.sp, fontWeight = FontWeight.ExtraBold, letterSpacing = 1.2.sp, textAlign = TextAlign.Center)
    if (LocalAppTheme.current.style == "mehana") {
        Spacer(Modifier.height(4.dp))
        ShevitsaMotif()
    }
    Spacer(Modifier.height(10.dp))
}

@Composable
private fun AidLine(badge: String, text: String, badgeColor: Color = GoldBright) {
    Row(Modifier.fillMaxWidth().padding(vertical = 3.dp), verticalAlignment = Alignment.CenterVertically) {
        Surface(shape = RoundedCornerShape(8.dp), color = badgeColor.copy(alpha = .16f), border = BorderStroke(1.dp, badgeColor.copy(alpha = .5f))) {
            Text(badge, color = badgeColor, fontSize = 11.sp, fontWeight = FontWeight.ExtraBold, modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp))
        }
        Spacer(Modifier.width(10.dp))
        Text(text, color = Ink, fontSize = 12.5.sp, lineHeight = 16.sp, modifier = Modifier.weight(1f))
    }
}

@Composable
private fun TableOverviewAid() {
    AidHeader(tr("THE BELOT TABLE", "МАСАТА ЗА БЕЛОТ"))
    Surface(
        shape = RoundedCornerShape(14.dp),
        color = Color.Black.copy(alpha = .28f),
        border = BorderStroke(1.dp, Gold.copy(alpha = .35f)),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(Modifier.padding(12.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            Chip(tr("Partner (Us)", "Партньор (Ние)"), GoldBright)
            Spacer(Modifier.height(8.dp))
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                Chip(tr("West (Them)", "Запад (Вие)"), Color(0xFFE07A6E))
                Text("♠ ♥ ♦ ♣", color = GoldBright, fontSize = 16.sp, fontWeight = FontWeight.Bold)
                Chip(tr("East (Them)", "Изток (Вие)"), Color(0xFFE07A6E))
            }
            Spacer(Modifier.height(8.dp))
            Chip(tr("You (Us)", "Вие (Ние)"), GoldBright)
        }
    }
    Spacer(Modifier.height(10.dp))
    AidLine("32", tr("Cards: 7, 8, 9, 10, J, Q, K, A in 4 suits (8 cards each)", "Карти: 7, 8, 9, 10, J, Q, K, A в 4 бои (по 8 карти)"))
    AidLine("↺", tr("Play goes counter-clockwise (or clockwise in Settings)", "Играе се обратно на часовника (или по часовника от Настройки)"))
    AidLine("151", tr("First team to reach 151 game points wins the match", "Първият отбор с 151 игрови точки печели"))
}

@Composable
private fun BidLadderAid(c: BelotController) {
    AidHeader(tr("BIDDING HIERARCHY", "РЕД НА ОБЯВИТЕ"))
    Row(horizontalArrangement = Arrangement.spacedBy(5.dp), verticalAlignment = Alignment.CenterVertically) {
        for (s in 0..3) {
            Surface(shape = RoundedCornerShape(8.dp), color = Color(0xFFFFFDF6), border = BorderStroke(1.dp, Gold)) {
                Text(
                    suitSymbol(Suit.entries[s]),
                    color = suitTint(Suit.entries[s], c.fourColor),
                    fontSize = 17.sp,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                )
            }
            Text("‹", color = InkDim, fontSize = 12.sp)
        }
        Chip(tr("NT", "БК"), GoldBright)
        Text("‹", color = InkDim, fontSize = 12.sp)
        Chip(tr("AT", "ВК"), GoldBright)
    }
    Spacer(Modifier.height(10.dp))
    AidLine("5 + 3", tr("Bid with 5 cards first; receive the last 3 cards once a contract is chosen.", "Наддавате с 5 карти; последните 3 идват след обявяването."))
    AidLine("×2", tr("Double: an opponent raises the stakes — winner of the deal takes all points ×2.", "Контра: противник удвоява залога — победителят взима всичко ×2."), Color(0xFFE07A6E))
    AidLine("×4", tr("Redouble: the declaring team doubles again to ×4!", "Реконтра: обявилият отбор удвоява отново до ×4!"), Color(0xFFE07A6E))
}

@Composable
private fun DeclarationsAid(c: BelotController) {
    AidHeader(tr("TRICK-1 DECLARATIONS", "ОБЯВЯВАНИЯ НА ПЪРВА РЪКА"))
    @Composable
    fun row(cards: List<Int>, title: String, pts: String) {
        Row(Modifier.fillMaxWidth().padding(vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
            Row(horizontalArrangement = Arrangement.spacedBy((-10).dp)) {
                cards.forEach { CardFace(it, c.fourColor, Modifier, 24.dp, 35.dp, small = true) }
            }
            Spacer(Modifier.width(10.dp))
            Text(title, color = Ink, fontSize = 12.5.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
            Text(pts, color = GoldBright, fontSize = 13.sp, fontWeight = FontWeight.ExtraBold)
        }
    }
    row(listOf(16 + 3, 16 + 4, 16 + 5), tr("Tierce (3 in a row)", "Терца (3 поредни)"), "+20")
    row(listOf(8 + 2, 8 + 3, 8 + 4, 8 + 5), tr("Quarte (4 in a row)", "Кварта (4 поредни)"), "+50")
    row(listOf(24 + 3, 24 + 4, 24 + 5, 24 + 6, 24 + 7), tr("Quinte (5–8 in a row)", "Квинта (5–8 поредни)"), "+100")
    row(listOf(4, 12, 20, 28), tr("Carré of Jacks / 9s / 10-Q-K-A", "Каре валета / 9-ки / 10-Q-K-A"), "+200 / 150 / 100")
    Spacer(Modifier.height(6.dp))
    AidLine("♥ K+Q", tr("Belot (+20): claimed when playing K or Q while holding the other. Never cancelled!", "Белот (+20): при игра на K или Q с другата в ръка. Не се изчиства!"))
}

@Composable
private fun ScoringAid() {
    AidHeader(tr("FROM RAW POINTS TO GAME POINTS", "ПРЕВРЪЩАНЕ НА ТОЧКИТЕ"))
    AidLine("16", tr("Total game points in a normal Suit deal (162 raw points).", "Общо игрови точки в обикновена боя (162 сурови точки)."))
    AidLine("26", tr("Total game points in All Trumps (258 raw) and No Trumps (260 raw).", "Общо игрови точки при Всичко коз (258) и Без коз (260)."))
    AidLine("+10", tr("Bonus raw points for winning the 8th (last) trick.", "Допълнителни 10 сурови точки за последната (8-а) ръка."))
    AidLine("0", tr("Inside (Вътре): if the declaring team scores less, opponents take all points!", "Вътре: ако обявилият отбор има по-малко, противниците взимат всичко!"), Color(0xFFE07A6E))
    AidLine("=", tr("Tie: defenders take half; the other half hangs for the winner of the next deal.", "Равно (висящи): защитата взима половината, останалото виси за следващата."))
    AidLine("+90", tr("Capot (taking all 8 tricks): adds 90 raw points (never ends a match at 151).", "Капо (всички 8 ръце): +90 сурови точки (капото не приключва играта)."))
}

@Composable
private fun PracticeCompleteAid(state: TutorialState, onStartGame: (match: Boolean) -> Unit) {
    AidHeader(tr("MINI-DEAL SCORECARD", "РЕЗУЛТАТ ОТ УПРАЖНЕНИЕТО"))
    val cardUs = state.step.cardPtsUs
    val cardThem = state.step.cardPtsThem
    val rawUs = cardUs + 10 + 20 + 20
    val rawThem = cardThem
    AidLine("♥", tr("Contract: ♥ Hearts (by You)", "Игра: ♥ Купа (обявена от Вас)"))
    AidLine("+$cardUs", tr("Your team's card points across the 4 tricks (opponents: $cardThem)", "Точки от карти за Вашия отбор (противници: $cardThem)"))
    AidLine("+10", tr("Last Trick bonus (A♠ won Trick 4)", "Последна ръка (A♠ спечели 4-ата ръка)"))
    AidLine("+20", tr("Tierce (J♥-Q♥-K♥) declared on Trick 1", "Терца (J♥-Q♥-K♥), обявена на първа ръка"))
    AidLine("+20", tr("Belot (K♥ + Q♥) claimed during play", "Белот (K♥ + Q♥), обявен по време на игра"))
    Spacer(Modifier.height(6.dp))
    Surface(
        shape = RoundedCornerShape(12.dp),
        color = PositiveBg,
        border = BorderStroke(1.dp, PositiveBorder),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Text(
            tr("Contract Made! Raw: Us $rawUs – Them $rawThem", "Играта е изкарана! Точки: Ние $rawUs – Вие $rawThem"),
            color = PositiveInk,
            fontSize = 13.sp,
            fontWeight = FontWeight.ExtraBold,
            textAlign = TextAlign.Center,
            modifier = Modifier.padding(vertical = 8.dp, horizontal = 10.dp),
        )
    }
    Spacer(Modifier.height(12.dp))
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Button(
            onClick = { onStartGame(false) },
            modifier = Modifier.weight(1f),
            colors = ButtonDefaults.buttonColors(containerColor = Color.White.copy(alpha = .14f), contentColor = Ink),
            contentPadding = PaddingValues(horizontal = 8.dp, vertical = 8.dp),
        ) { Text(tr("Single deal", "Една раздавка"), fontSize = 12.sp, fontWeight = FontWeight.Bold, maxLines = 1) }
        Button(
            onClick = { onStartGame(true) },
            modifier = Modifier.weight(1f),
            colors = ButtonDefaults.buttonColors(containerColor = GoldBright, contentColor = Wood),
            contentPadding = PaddingValues(horizontal = 8.dp, vertical = 8.dp),
        ) { Text(tr("Game to 151", "Игра до 151"), fontSize = 12.sp, fontWeight = FontWeight.ExtraBold, maxLines = 1) }
    }
}
