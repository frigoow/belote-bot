package com.cardtable.belot

import com.cardtable.platform.Lang
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotEquals
import kotlin.test.assertTrue

class BelotTutorialTest {
    private val originalLang = Lang.code

    @AfterTest
    fun restoreLang() {
        Lang.code = originalLang
    }

    @Test
    fun curriculumIntegrityAndBilingualStrings() {
        val steps = BelotTutorialCurriculum.allStepsForInspection()
        assertEquals(23, steps.size)
        assertEquals(TutorialChapter.entries.toSet(), steps.map { it.chapter }.toSet())
        assertEquals(steps.size, steps.map { it.id }.toSet().size, "Duplicate step IDs")

        steps.forEach { s ->
            assertTrue(s.hand.all { it in 0..31 }, "${s.id} invalid hand card")
            assertTrue(s.trickCards.all { it in 0..31 }, "${s.id} invalid trick card")
            assertEquals(s.trickCards.size, s.trickSeats.size, "${s.id} trick cards/seats mismatch")

            val followCards = (s.action as? TutorialAction.PlayCard)?.followUp?.map { it.second }.orEmpty()
            val allCards = s.hand + s.trickCards + followCards
            assertEquals(allCards.size, allCards.toSet().size, "${s.id} contains duplicate cards: $allCards")

            when (val a = s.action) {
                is TutorialAction.PlayCard -> {
                    assertTrue(a.accepted.isNotEmpty(), "${s.id} accepted empty")
                    assertTrue(a.best in a.accepted, "${s.id} best not in accepted")
                    assertTrue(a.accepted.all { it in s.hand }, "${s.id} accepted card not in hand")
                }
                is TutorialAction.MakeBid -> {
                    assertTrue(a.accepted.isNotEmpty(), "${s.id} accepted bids empty")
                    assertTrue(a.best in a.accepted, "${s.id} best bid not in accepted")
                    assertTrue(a.accepted.all { it in a.legalBids }, "${s.id} accepted bid not legal")
                }
                is TutorialAction.MakeDeclaration -> {
                    assertTrue(a.offered.isNotEmpty(), "${s.id} offered empty")
                    assertTrue(a.mustIncludeIndices.all { it in a.offered.indices }, "${s.id} invalid mustInclude")
                }
                is TutorialAction.Quiz -> {
                    assertTrue(a.options.count { it.correct } == 1, "${s.id} quiz must have 1 correct option")
                }
                TutorialAction.InfoOnly -> Unit
            }

            Lang.code = "en"
            val enTitle = s.title().trim()
            val enBody = s.body().trim()
            Lang.code = "bg"
            val bgTitle = s.title().trim()
            val bgBody = s.body().trim()
            assertTrue(enTitle.isNotEmpty() && enBody.isNotEmpty(), "${s.id} empty EN text")
            assertTrue(bgTitle.isNotEmpty() && bgBody.isNotEmpty(), "${s.id} empty BG text")
            assertNotEquals(enTitle, bgTitle, "${s.id} EN and BG titles identical")
            assertNotEquals(enBody, bgBody, "${s.id} EN and BG bodies identical")
        }
    }

    @Test
    fun fullWalkthroughWithWrongAttemptsAndHints() {
        Lang.code = "en"
        val state = TutorialState()
        for (idx in 0 until state.totalSteps) {
            state.goTo(idx)
            val s = state.step
            when (val a = s.action) {
                TutorialAction.InfoOnly -> {
                    assertTrue(state.completed, "${s.id} InfoOnly should start completed")
                }
                is TutorialAction.PlayCard -> {
                    assertFalse(state.completed)
                    val wrongCard = state.currentHand.firstOrNull { it !in a.accepted }
                    if (wrongCard != null) {
                        state.onCardTap(wrongCard)
                        assertFalse(state.completed, "${s.id} wrong card should not complete")
                        assertFalse(state.feedbackPositive)
                        assertTrue(state.feedback.isNotBlank())
                        state.onCardTap(wrongCard)
                        assertTrue(state.hintShown, "${s.id} hint should auto-show after 2 misses")
                    }
                    state.onCardTap(a.best)
                    if (a.requireBelot) {
                        assertEquals(a.best, state.pendingBelotCard)
                        // Refusing Belot must coach the player and keep the step open
                        state.onConfirmBelot(false)
                        assertFalse(state.completed)
                        assertFalse(state.feedbackPositive)
                        // Now play and claim Belot
                        state.onCardTap(a.best)
                        state.onConfirmBelot(true)
                    }
                    assertTrue(state.completed, "${s.id} should complete after best play")
                    assertTrue(state.feedbackPositive)
                }
                is TutorialAction.MakeBid -> {
                    assertFalse(state.completed)
                    val wrongBid = a.legalBids.first { it !in a.accepted }
                    state.onBidTap(wrongBid)
                    assertFalse(state.completed)
                    assertFalse(state.feedbackPositive)
                    state.onBidTap(wrongBid)
                    assertTrue(state.hintShown)
                    state.onBidTap(a.best)
                    assertTrue(state.completed)
                    assertTrue(state.feedbackPositive)
                }
                is TutorialAction.MakeDeclaration -> {
                    assertFalse(state.completed)
                    state.onDeclareSubmit(0)
                    assertFalse(state.completed)
                    assertFalse(state.feedbackPositive)
                    val allMask = (1 shl a.offered.size) - 1
                    state.onDeclareSubmit(allMask)
                    assertTrue(state.completed)
                    assertTrue(state.feedbackPositive)
                }
                is TutorialAction.Quiz -> {
                    assertFalse(state.completed)
                    val wrongOpt = a.options.first { !it.correct }
                    state.onQuizSelect(wrongOpt.id)
                    assertFalse(state.completed)
                    assertFalse(state.feedbackPositive)
                    val rightOpt = a.options.first { it.correct }
                    state.onQuizSelect(rightOpt.id)
                    assertTrue(state.completed)
                    assertTrue(state.feedbackPositive)
                }
            }
            if (idx < state.totalSteps - 1) {
                assertTrue(state.canGoNext, "${s.id} should allow Next")
            }
        }
        assertTrue(TutorialChapter.entries.all { state.isChapterCompleted(it) })
    }

    @Test
    fun practiceMiniDealAlternateBelotCardBranch() {
        val state = TutorialState()
        val trick2Idx = BelotTutorialCurriculum.allStepsForInspection().indexOfFirst { it.id == "practice_trick2" }
        assertTrue(trick2Idx >= 0)
        state.goTo(trick2Idx)

        val queenHearts = 2 * 8 + 5
        val kingHearts = 2 * 8 + 6
        state.onCardTap(queenHearts)
        assertEquals(queenHearts, state.pendingBelotCard)
        state.onConfirmBelot(true)
        assertTrue(state.completed)

        state.next()
        assertEquals("practice_trick3", state.step.id)
        assertTrue(kingHearts in state.currentHand, "Remaining trump should switch to K♥ when Q♥ was played")
        assertFalse(queenHearts in state.currentHand)

        state.onCardTap(kingHearts)
        assertTrue(state.completed)
        state.next()
        assertEquals("practice_trick4", state.step.id)
        assertEquals(59, state.step.cardPtsUs)
        assertEquals(28, state.step.cardPtsThem)
    }
}
