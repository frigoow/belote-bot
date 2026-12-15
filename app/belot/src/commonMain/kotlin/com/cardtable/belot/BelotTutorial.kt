package com.cardtable.belot

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.cardtable.platform.tr

/** Card helper: suit (0=♣, 1=♦, 2=♥, 3=♠) × 8 + rank (0=7 .. 7=A). */
private object TutCards {
    const val CLUBS = 0
    const val DIAMONDS = 1
    const val HEARTS = 2
    const val SPADES = 3

    const val R7 = 0
    const val R8 = 1
    const val R9 = 2
    const val R10 = 3
    const val RJ = 4
    const val RQ = 5
    const val RK = 6
    const val RA = 7

    fun c(suit: Int, rank: Int): Int = suit * 8 + rank

    val C7 = c(CLUBS, R7); val C8 = c(CLUBS, R8); val C9 = c(CLUBS, R9); val C10 = c(CLUBS, R10)
    val CJ = c(CLUBS, RJ); val CQ = c(CLUBS, RQ); val CK = c(CLUBS, RK); val CA = c(CLUBS, RA)

    val D7 = c(DIAMONDS, R7); val D8 = c(DIAMONDS, R8); val D9 = c(DIAMONDS, R9); val D10 = c(DIAMONDS, R10)
    val DJ = c(DIAMONDS, RJ); val DQ = c(DIAMONDS, RQ); val DK = c(DIAMONDS, RK); val DA = c(DIAMONDS, RA)

    val H7 = c(HEARTS, R7); val H8 = c(HEARTS, R8); val H9 = c(HEARTS, R9); val H10 = c(HEARTS, R10)
    val HJ = c(HEARTS, RJ); val HQ = c(HEARTS, RQ); val HK = c(HEARTS, RK); val HA = c(HEARTS, RA)

    val S7 = c(SPADES, R7); val S8 = c(SPADES, R8); val S9 = c(SPADES, R9); val S10 = c(SPADES, R10)
    val SJ = c(SPADES, RJ); val SQ = c(SPADES, RQ); val SK = c(SPADES, RK); val SA = c(SPADES, RA)
}

fun cardLabel(card: Int): String {
    val ranks = arrayOf("7", "8", "9", "10", "J", "Q", "K", "A")
    val suits = arrayOf("♣", "♦", "♥", "♠")
    return ranks[card % 8] + suits[card / 8] + "\uFE0E"
}

enum class TutorialChapter(val number: Int) {
    BASICS(1),
    AUCTION(2),
    RUFFING(3),
    CONTRACTS(4),
    DECLARATIONS(5),
    SCORING(6),
    PRACTICE(7);

    fun title(): String = when (this) {
        BASICS -> tr("The Table & Cards", "Масата и картите")
        AUCTION -> tr("The Auction", "Обявяване")
        RUFFING -> tr("Following Suit & Ruffing", "Цвят и цакане")
        CONTRACTS -> tr("All Trumps & No Trumps", "Всичко коз и Без коз")
        DECLARATIONS -> tr("Declarations & Belot", "Обявявания и Белот")
        SCORING -> tr("Scoring & 151", "Точкуване и 151")
        PRACTICE -> tr("Guided Mini-Deal", "Упражнение")
    }
}

enum class VisualAid {
    NONE,
    TABLE_OVERVIEW,
    TRUMP_VS_PLAIN_ORDER,
    BID_LADDER,
    DECLARATIONS_TABLE,
    SCORING_SUMMARY,
    PRACTICE_COMPLETE,
}

data class QuizOption(
    val id: String,
    val label: () -> String,
    val correct: Boolean,
    val feedback: () -> String,
)

sealed interface TutorialAction {
    data object InfoOnly : TutorialAction

    data class PlayCard(
        val accepted: Set<Int>,
        val best: Int,
        val requireBelot: Boolean = false,
        val wrongFeedback: (Int) -> String,
        val successFeedback: (Int) -> String,
        val followUp: List<Pair<Int, Int>> = emptyList(),
        val winnerSeat: Int = HUMAN,
    ) : TutorialAction

    data class MakeBid(
        val legalBids: Set<Int>,
        val accepted: Set<Int>,
        val best: Int,
        val wrongFeedback: (Int) -> String,
        val successFeedback: (Int) -> String,
        val afterContract: Int = 0,
        val afterDoubling: Int = 0,
        val afterContractSeat: Int = -1,
        val dealExtraCards: List<Int> = emptyList(),
    ) : TutorialAction

    data class MakeDeclaration(
        val offered: List<Offered>,
        val mustIncludeIndices: Set<Int>,
        val wrongFeedback: () -> String,
        val successFeedback: () -> String,
    ) : TutorialAction

    data class Quiz(
        val options: List<QuizOption>,
    ) : TutorialAction
}

data class TutorialStep(
    val id: String,
    val chapter: TutorialChapter,
    val title: () -> String,
    val body: () -> String,
    val contract: Int = 0,
    val doubling: Int = 0,
    val contractSeat: Int = -1,
    val dealer: Int = 3,
    val first: Int = 1,
    val hand: List<Int> = emptyList(),
    val handCounts: List<Int> = List(4) { 0 },
    val trickCards: List<Int> = emptyList(),
    val trickSeats: List<Int> = emptyList(),
    val bubbles: Map<Int, List<() -> Bubble>> = emptyMap(),
    val scoreUs: Int = 0,
    val scoreThem: Int = 0,
    val cardPtsUs: Int = 0,
    val cardPtsThem: Int = 0,
    val visualAid: VisualAid = VisualAid.NONE,
    val action: TutorialAction = TutorialAction.InfoOnly,
)

object BelotTutorialCurriculum {
    private val baseSteps: List<TutorialStep> = buildBaseSteps()

    val count: Int get() = baseSteps.size

    fun stepAt(index: Int, practiceBelotCard: Int = TutCards.HK): TutorialStep {
        val i = index.coerceIn(0, baseSteps.lastIndex)
        val raw = baseSteps[i]
        return when (raw.id) {
            "practice_trick3" -> {
                val trumpLeft = if (practiceBelotCard == TutCards.HK) TutCards.HQ else TutCards.HK
                val themPts = if (practiceBelotCard == TutCards.HK) 29 else 28
                raw.copy(
                    hand = listOf(trumpLeft, TutCards.SA),
                    cardPtsThem = themPts,
                    action = TutorialAction.PlayCard(
                        accepted = setOf(trumpLeft),
                        best = trumpLeft,
                        wrongFeedback = { card ->
                            if (card == TutCards.SA) {
                                tr(
                                    "You have no Clubs (♣). East's A♣ is winning — in a suit contract, when you can't follow suit and an opponent holds the trick, you must ruff with a trump (${cardLabel(trumpLeft)})!",
                                    "Нямате спатии (♣). A♣ на противника печели — при игра на боя, когато нямате от цвета и противник държи ръката, сте длъжни да цакате с коз (${cardLabel(trumpLeft)})!",
                                )
                            } else {
                                tr("Play your trump ${cardLabel(trumpLeft)}.", "Изиграйте коза си ${cardLabel(trumpLeft)}.")
                            }
                        },
                        successFeedback = { card ->
                            val pts = 25 + cardPoints(card, 3)
                            tr(
                                "Ruffed! You had no Clubs, so you played ${cardLabel(card)} and captured East's A♣ + 10♣ + K♣ ($pts pts)!",
                                "Цакано! Нямахте спатия, изиграхте ${cardLabel(card)} и прибрахте A♣ + 10♣ + K♣ ($pts точки)!",
                            )
                        },
                    ),
                )
            }
            "practice_trick4" -> {
                val usPts = if (practiceBelotCard == TutCards.HK) 58 else 59
                val themPts = if (practiceBelotCard == TutCards.HK) 29 else 28
                raw.copy(cardPtsUs = usPts, cardPtsThem = themPts)
            }
            "practice_complete" -> {
                val usPts = if (practiceBelotCard == TutCards.HK) 83 else 84
                val themPts = if (practiceBelotCard == TutCards.HK) 29 else 28
                raw.copy(cardPtsUs = usPts, cardPtsThem = themPts)
            }
            else -> raw
        }
    }

    fun allStepsForInspection(): List<TutorialStep> = baseSteps

    fun firstIndexOf(chapter: TutorialChapter): Int =
        baseSteps.indexOfFirst { it.chapter == chapter }.coerceAtLeast(0)

    fun indicesOf(chapter: TutorialChapter): List<Int> =
        baseSteps.mapIndexedNotNull { index, s -> if (s.chapter == chapter) index else null }

    private fun buildBaseSteps(): List<TutorialStep> = listOf(
        // ---------------- Chapter 1: Basics ----------------
        TutorialStep(
            id = "basics_welcome",
            chapter = TutorialChapter.BASICS,
            title = { tr("Welcome to the Mehana — Bulgarian Belot", "Добре дошли в механата — Български белот") },
            body = {
                tr(
                    "Pull up a chair at the mehana table! Bulgarian Bridge-Belot is played by 4 players in two teams: You & your Partner across from you (Us) against East & West (Them). The deck has 32 cards (7 through Ace), and the first team to 151 game points wins!",
                    "Заповядайте на масата в механата! Българският бридж-белот се играе от 4 играчи в два отбора: Вие и партньорът срещу вас (Ние) срещу Изток и Запад (Вие). Тестето има 32 карти (от 7 до Асо), а първият отбор със 151 точки печели!",
                )
            },
            hand = emptyList(),
            handCounts = listOf(0, 8, 8, 8),
            visualAid = VisualAid.TABLE_OVERVIEW,
            action = TutorialAction.InfoOnly,
        ),
        TutorialStep(
            id = "basics_trump_power",
            chapter = TutorialChapter.BASICS,
            title = { tr("Trump Strength: Jack & Nine", "Силата на козовете: Вале и Деветка") },
            body = {
                tr(
                    "Hearts (♥) are trump. In trump suits the ranking is special: J (20 pts) > 9 (14) > A (11) > 10 (10) > K (4) > Q (3) > 8 > 7. When trump is led, you must follow suit AND beat the highest card on the table if you can!",
                    "Купата (♥) е коз. В козовата боя редът е специален: J (20 т.) > 9 (14) > A (11) > 10 (10) > K (4) > Q (3) > 8 > 7. Когато се иска коз, сте длъжни да отговорите и да качите по-силна карта, ако имате!",
                )
            },
            contract = 3,
            contractSeat = 0,
            first = 1,
            hand = listOf(TutCards.HJ, TutCards.HQ, TutCards.C10, TutCards.S8),
            handCounts = listOf(4, 3, 3, 3),
            trickCards = listOf(TutCards.HA, TutCards.H7, TutCards.H8),
            trickSeats = listOf(1, 2, 3),
            visualAid = VisualAid.TRUMP_VS_PLAIN_ORDER,
            action = TutorialAction.PlayCard(
                accepted = setOf(TutCards.HJ),
                best = TutCards.HJ,
                wrongFeedback = { card ->
                    when (card) {
                        TutCards.HQ -> tr(
                            "Q♥ is weaker than A♥, and you must beat A♥ when trump is led! In trump, J♥ beats A♥.",
                            "Q♥ е по-слаба от A♥, а при поискан коз трябва да качите! При козовете J♥ бие A♥.",
                        )
                        else -> tr(
                            "Trump (♥) was led and you hold Hearts — you must follow suit and beat A♥ with J♥!",
                            "Поискан е коз (♥) и имате купи — длъжни сте да отговорите и да биете A♥ с J♥!",
                        )
                    }
                },
                successFeedback = {
                    tr(
                        "Well done! J♥ (20 pts) is the strongest trump and beats A♥, winning a 31-point trick!",
                        "Браво! J♥ (20 т.) е най-силният коз и бие A♥, като печели ръка от 31 точки!",
                    )
                },
            ),
        ),
        TutorialStep(
            id = "basics_plain_order",
            chapter = TutorialChapter.BASICS,
            title = { tr("Plain Suits: Ace & Ten", "Обикновени бои: Асо и Десетка") },
            body = {
                tr(
                    "Hearts (♥) are trump, but Clubs (♣) were led. Non-trump suits use plain order: A (11) > 10 (10) > K (4) > Q (3) > J (2) > 9 > 8 > 7. You have Clubs, so you must follow suit — win the trick!",
                    "Купата (♥) е коз, но е поискана спатия (♣). Обикновените бои следват реда: A (11) > 10 (10) > K (4) > Q (3) > J (2) > 9 > 8 > 7. Имате спатии и трябва да отговорите — вземете ръката!",
                )
            },
            contract = 3,
            contractSeat = 0,
            first = 1,
            hand = listOf(TutCards.C10, TutCards.CQ, TutCards.CJ, TutCards.H9),
            handCounts = listOf(4, 3, 3, 3),
            trickCards = listOf(TutCards.CK, TutCards.C8, TutCards.C7),
            trickSeats = listOf(1, 2, 3),
            action = TutorialAction.PlayCard(
                accepted = setOf(TutCards.C10),
                best = TutCards.C10,
                wrongFeedback = { card ->
                    when (card) {
                        TutCards.H9 -> tr(
                            "You still have Clubs (♣)! You cannot play a trump until you run out of the led suit.",
                            "Все още имате спатии (♣)! Не може да цакате с коз, докато имате от искания цвят.",
                        )
                        else -> tr(
                            "In a plain suit, 10 beats K, Q, and J! Play 10♣ to win East's K♣.",
                            "В обикновена боя 10 бие K, Q и J! Изиграйте 10♣, за да вземете K♣.",
                        )
                    }
                },
                successFeedback = {
                    tr(
                        "Nice! 10♣ (10 pts) outranks K♣, Q♣, and J♣ in plain suits — you take 14 points!",
                        "Точно така! 10♣ (10 т.) е по-силна от K♣, Q♣ и J♣ в обикновена боя — печелите 14 точки!",
                    )
                },
            ),
        ),

        // ---------------- Chapter 2: Auction ----------------
        TutorialStep(
            id = "auction_intro",
            chapter = TutorialChapter.AUCTION,
            title = { tr("How Bidding Works", "Как протича наддаването") },
            body = {
                tr(
                    "Each player first receives 5 cards to bid. Contracts climb in strict order: ♣ < ♦ < ♥ < ♠ < No Trumps < All Trumps. Opponents may Double (×2) a contract, and the declaring team can Redouble (×4). After the auction, everyone gets their final 3 cards.",
                    "Първо всеки получава по 5 карти за наддаване. Обявите растат в строг ред: ♣ < ♦ < ♥ < ♠ < Без коз < Всичко коз. Противниците могат да кажат Контра (×2), а обявилият отбор — Реконтра (×4). След края на наддаването всеки получава последните 3 карти.",
                )
            },
            handCounts = listOf(5, 5, 5, 5),
            visualAid = VisualAid.BID_LADDER,
            action = TutorialAction.InfoOnly,
        ),
        TutorialStep(
            id = "auction_bid_spades",
            chapter = TutorialChapter.AUCTION,
            title = { tr("Outbidding with a Strong Suit", "Наддаване със силна боя") },
            body = {
                tr(
                    "East opened ♥ Hearts, followed by two Passes. Look at your 5 cards: you hold J♠, 9♠, and A♠ — the three highest trumps in Spades! Spades outranks Hearts, so bid ♠ Spades.",
                    "Изток обяви ♥ Купа, последваха два паса. Погледнете 5-те си карти: държите J♠, 9♠ и A♠ — трите най-силни коза в пика! Пиката е по-висока от купата, обявете ♠ Пика.",
                )
            },
            first = 1,
            hand = listOf(TutCards.SJ, TutCards.S9, TutCards.SA, TutCards.DK, TutCards.C8),
            handCounts = listOf(5, 5, 5, 5),
            bubbles = mapOf(
                1 to listOf { Bubble(bidLabel(3), suit = 2) },
                2 to listOf { Bubble(bidLabel(0)) },
                3 to listOf { Bubble(bidLabel(0)) },
            ),
            action = TutorialAction.MakeBid(
                legalBids = setOf(0, 4, 5, 6, 7),
                accepted = setOf(4),
                best = 4,
                afterContract = 4,
                afterContractSeat = 0,
                dealExtraCards = listOf(TutCards.SQ, TutCards.D10, TutCards.H7),
                wrongFeedback = { bid ->
                    when (bid) {
                        0 -> tr("Don't pass with J-9-A of Spades! You can outbid ♥ with ♠.", "Не пасувайте с J-9-A пика! Можете да наддадете ♥ с ♠.")
                        7 -> tr("Doubling ♥ when you hold three top Spades gives up an easy Spades contract. Bid ♠!", "Контра на ♥ при три топ пики не е изгодна — обявете ♠ Пика!")
                        5 -> tr("No Trumps drops the special value of J and 9. With J♠-9♠-A♠, bid ♠ Spades!", "Без коз отнема силата на J и 9. С J♠-9♠-A♠ обявете ♠ Пика!")
                        else -> tr("Your hand is built around Spades (J♠-9♠-A♠), not All Trumps. Tap ♠!", "Ръката ви е за Пика (J♠-9♠-A♠), не за Всичко коз. Изберете ♠!")
                    }
                },
                successFeedback = {
                    tr(
                        "Great bid! Everyone passes, ♠ Spades becomes the contract, and you receive your final 3 cards.",
                        "Отлична обява! Всички пасуват, ♠ Пика става играта и получавате последните 3 карти.",
                    )
                },
            ),
        ),
        TutorialStep(
            id = "auction_double",
            chapter = TutorialChapter.AUCTION,
            title = { tr("Doubling (Kontra) an Opponent", "Контра на противникова обява") },
            body = {
                tr(
                    "East bid ♣ Clubs! Look at your hand: you hold J♣, 9♣, A♣ (the three top Clubs!) plus A♥ and A♠. East is likely in big trouble — tap Double (Kontra, ×2) to double all points on this deal!",
                    "Изток обяви ♣ Спатия! Вижте картите си: имате J♣, 9♣, A♣ (трите най-силни спатии!) плюс A♥ и A♠. Изток трудно ще изкара играта — натиснете Контра (×2)!",
                )
            },
            first = 1,
            hand = listOf(TutCards.CJ, TutCards.C9, TutCards.CA, TutCards.HA, TutCards.SA),
            handCounts = listOf(5, 5, 5, 5),
            bubbles = mapOf(
                1 to listOf { Bubble(bidLabel(1), suit = 0) },
                2 to listOf { Bubble(bidLabel(0)) },
                3 to listOf { Bubble(bidLabel(0)) },
            ),
            action = TutorialAction.MakeBid(
                legalBids = setOf(0, 2, 3, 4, 5, 6, 7),
                accepted = setOf(7),
                best = 7,
                afterContract = 1,
                afterDoubling = 1,
                afterContractSeat = 1,
                wrongFeedback = { bid ->
                    when (bid) {
                        0 -> tr("Passing lets East escape lightly! Double (×2) to punish their Clubs bid.", "Пасът ще спаси Изток! Кажете Контра (×2), за да ги накажете.")
                        else -> tr("Why play another contract when you hold East's trumps (J♣-9♣-A♣)? Tap Double!", "Защо да обявявате друга игра, щом държите козовете на Изток (J♣-9♣-A♣)? Изберете Контра!")
                    }
                },
                successFeedback = {
                    tr(
                        "Doubled (×2)! Doubling keeps ♣ Clubs as East's contract, and the winner of the deal scores everything doubled!",
                        "Контра (×2)! Играта остава ♣ Спатия на Изток, а победителят в раздавката взима всички точки удвоени!",
                    )
                },
            ),
        ),

        // ---------------- Chapter 3: Following Suit & Ruffing ----------------
        TutorialStep(
            id = "ruff_mandatory",
            chapter = TutorialChapter.RUFFING,
            title = { tr("Mandatory Ruffing", "Задължително цакане") },
            body = {
                tr(
                    "Spades (♠) are trump and East led A♦. You have NO Diamonds, and an opponent is winning the trick. In Bulgarian Belot, you MUST ruff with a trump! Which Spade should you spend?",
                    "Пиката (♠) е коз и Изток изигра A♦. Нямате каро, а противник държи ръката. В българския белот сте ДЛЪЖНИ да цакате с коз! С коя пика е по-добре да цакате?",
                )
            },
            contract = 4,
            contractSeat = 1,
            first = 1,
            hand = listOf(TutCards.SQ, TutCards.S8, TutCards.H10, TutCards.CK),
            handCounts = listOf(4, 3, 3, 3),
            trickCards = listOf(TutCards.DA, TutCards.D7, TutCards.D8),
            trickSeats = listOf(1, 2, 3),
            action = TutorialAction.PlayCard(
                accepted = setOf(TutCards.S8, TutCards.SQ),
                best = TutCards.S8,
                wrongFeedback = {
                    tr(
                        "You are void in ♦ and an opponent is winning — discarding a plain card is illegal here. You must ruff with ♠!",
                        "Нямате ♦ и противник печели — не може да чистите обикновена карта. Трябва да цакате с ♠!",
                    )
                },
                successFeedback = { card ->
                    if (card == TutCards.S8) {
                        tr(
                            "Smart! Any trump wins the trick, so ruffing with 8♠ saves Q♠ (3 pts) for later!",
                            "Умно! Всеки коз печели ръката, така че цакането с 8♠ запазва Q♠ (3 т.) за по-късно!",
                        )
                    } else {
                        tr(
                            "Legal ruff — you win A♦! Tip: 8♠ would also win while saving Q♠ (3 pts).",
                            "Вярно цакане — печелите A♦! Съвет: 8♠ също печели и запазва Q♠ (3 т.).",
                        )
                    }
                },
            ),
        ),
        TutorialStep(
            id = "ruff_partner_winning",
            chapter = TutorialChapter.RUFFING,
            title = { tr("When Partner Holds the Trick", "Когато партньорът държи ръката") },
            body = {
                tr(
                    "Spades (♠) are trump. You have no Diamonds, and your Partner (North) is winning with A♦! Because your partner holds the trick, you do NOT have to ruff. Help your team by throwing points!",
                    "Пиката (♠) е коз. Нямате каро, а партньорът ви (Север) печели с A♦! Щом партньорът държи ръката, НЕ сте длъжни да цакате. Помогнете на отбора си с точки!",
                )
            },
            contract = 4,
            contractSeat = 0,
            first = 1,
            hand = listOf(TutCards.S9, TutCards.H10, TutCards.C7, TutCards.C8),
            handCounts = listOf(4, 3, 3, 3),
            trickCards = listOf(TutCards.DK, TutCards.DA, TutCards.D9),
            trickSeats = listOf(1, 2, 3),
            action = TutorialAction.PlayCard(
                accepted = setOf(TutCards.H10),
                best = TutCards.H10,
                wrongFeedback = { card ->
                    when (card) {
                        TutCards.S9 -> tr(
                            "Don't waste your valuable 9♠ (14 pts) when partner is already winning! Play 10♥ (+10 pts) to your partner's trick.",
                            "Не хабете ценната 9♠ (14 т.), щом партньорът вече печели! Пуснете му 10♥ (+10 т.).",
                        )
                        else -> tr(
                            "Partner is winning cleanly — instead of a 0-point card, feed 10♥ (+10 pts) to your team!",
                            "Партньорът печели сигурно — вместо карта с 0 точки, пуснете 10♥ (+10 т.) за отбора!",
                        )
                    }
                },
                successFeedback = {
                    tr(
                        "Great teamwork! Feeding 10♥ (+10 pts) gives your team a 25-point trick while keeping 9♠ safe!",
                        "Отлична отборна игра! Подаването на 10♥ (+10 т.) прави ръката 25 точки и пази 9♠!",
                    )
                },
            ),
        ),
        TutorialStep(
            id = "ruff_overruff",
            chapter = TutorialChapter.RUFFING,
            title = { tr("Overruffing & No Undertrumping", "Надцакане — без подцакване") },
            body = {
                tr(
                    "Spades (♠) are trump and East led A♣. West already ruffed with 10♠! You have no Clubs: you MUST overruff if you can (J♠ beats 10♠). You are never allowed to undertrump with 7♠!",
                    "Пиката (♠) е коз и Изток изигра A♣. Запад вече цака с 10♠! Нямате спатии: ДЛЪЖНИ сте да надцакате, щом можете (J♠ бие 10♠). Подцакването със 7♠ е забранено!",
                )
            },
            contract = 4,
            contractSeat = 1,
            first = 1,
            hand = listOf(TutCards.SJ, TutCards.S7, TutCards.HK, TutCards.D8),
            handCounts = listOf(4, 3, 3, 3),
            trickCards = listOf(TutCards.CA, TutCards.C8, TutCards.S10),
            trickSeats = listOf(1, 2, 3),
            action = TutorialAction.PlayCard(
                accepted = setOf(TutCards.SJ),
                best = TutCards.SJ,
                wrongFeedback = { card ->
                    when (card) {
                        TutCards.S7 -> tr(
                            "Undertrumping (playing a lower trump like 7♠ under 10♠) is illegal! Overruff with J♠.",
                            "Подцакването (по-слаб коз като 7♠ под 10♠) е забранено! Надцакайте с J♠.",
                        )
                        else -> tr(
                            "West ruffed with 10♠ and you hold J♠ — you must overruff with J♠!",
                            "Запад цака с 10♠, а вие имате J♠ — длъжни сте да надцакате с J♠!",
                        )
                    }
                },
                successFeedback = {
                    tr(
                        "Boom! J♠ overruffs 10♠ and captures a massive 41-point trick!",
                        "Бум! J♠ надцаква 10♠ и печели огромна ръка от 41 точки!",
                    )
                },
            ),
        ),

        // ---------------- Chapter 4: All Trumps & No Trumps ----------------
        TutorialStep(
            id = "contracts_all_trumps",
            chapter = TutorialChapter.CONTRACTS,
            title = { tr("All Trumps (AT)", "Всичко коз (ВК)") },
            body = {
                tr(
                    "In All Trumps, EVERY suit uses trump order (J > 9 > A > 10 > K > Q > 8 > 7). Crucially, you must beat the highest card of the led suit if you can — EVEN when your partner is currently winning!",
                    "При Всичко коз ВСЯКА боя следва козовия ред (J > 9 > A > 10 > K > Q > 8 > 7). Важно правило: трябва да качите по-силна карта от исканата боя, ако можете — ДОРИ когато партньорът ви води!",
                )
            },
            contract = 6,
            contractSeat = 0,
            first = 1,
            hand = listOf(TutCards.DJ, TutCards.D8, TutCards.SA, TutCards.C10),
            handCounts = listOf(4, 3, 3, 3),
            trickCards = listOf(TutCards.DA, TutCards.D9, TutCards.D7),
            trickSeats = listOf(1, 2, 3),
            action = TutorialAction.PlayCard(
                accepted = setOf(TutCards.DJ),
                best = TutCards.DJ,
                wrongFeedback = { card ->
                    when (card) {
                        TutCards.D8 -> tr(
                            "In All Trumps you must climb above Partner's 9♦ if you can! Play J♦.",
                            "При Всичко коз сте длъжни да качите над 9♦ на партньора, щом можете! Изиграйте J♦.",
                        )
                        else -> tr(
                            "Diamonds (♦) were led and you hold J♦ — you must follow suit and beat 9♦!",
                            "Поискано е каро (♦), а имате J♦ — трябва да отговорите и да биете 9♦!",
                        )
                    }
                },
                successFeedback = {
                    tr(
                        "Correct! Even though Partner was winning with 9♦, All Trumps requires playing J♦ (45 pts)!",
                        "Вярно! Въпреки че партньорът водеше с 9♦, при Всичко коз задължително се качва J♦ (45 т.)!",
                    )
                },
            ),
        ),
        TutorialStep(
            id = "contracts_no_trumps",
            chapter = TutorialChapter.CONTRACTS,
            title = { tr("No Trumps (NT)", "Без коз (БК)") },
            body = {
                tr(
                    "In No Trumps, EVERY suit uses plain order (A > 10 > K > Q > J > 9 > 8 > 7): Jacks are worth only 2 and Nines 0! There is no ruffing, no declarations, and all card points are DOUBLED at the end.",
                    "При Без коз ВСЯКА боя следва обикновения ред (A > 10 > K > Q > J > 9 > 8 > 7): валетата носят 2 т., а деветките 0! Няма цакане, няма обявявания и накрая точките се УДВОЯВАТ.",
                )
            },
            contract = 5,
            contractSeat = 0,
            first = 1,
            hand = listOf(TutCards.HA, TutCards.H7, TutCards.SJ, TutCards.S9),
            handCounts = listOf(4, 3, 3, 3),
            trickCards = listOf(TutCards.HJ, TutCards.H9, TutCards.HQ),
            trickSeats = listOf(1, 2, 3),
            action = TutorialAction.PlayCard(
                accepted = setOf(TutCards.HA),
                best = TutCards.HA,
                wrongFeedback = { card ->
                    when (card) {
                        TutCards.H7 -> tr(
                            "In No Trumps there's no obligation to beat, so 7♥ is legal, but West's Q♥ beats East's J♥! Take those points with A♥!",
                            "При Без коз няма задължение да качвате, но Q♥ на Запад бие! Вземете точките с A♥!",
                        )
                        else -> tr(
                            "Hearts (♥) were led — you must follow suit with A♥!",
                            "Поискана е купа (♥) — трябва да отговорите с A♥!",
                        )
                    }
                },
                successFeedback = {
                    tr(
                        "Got it! Notice Q♥ was beating J♥ and 9♥ in No Trumps — and your A♥ wins 16 pts (32 raw after ×2)!",
                        "Точно! Видяхте, че при Без коз Q♥ бие J♥ и 9♥, а вашето A♥ взима 16 т. (32 след ×2)!",
                    )
                },
            ),
        ),

        // ---------------- Chapter 5: Declarations & Belot ----------------
        TutorialStep(
            id = "decl_overview",
            chapter = TutorialChapter.DECLARATIONS,
            title = { tr("Combinations & Belot", "Комбинации и Белот") },
            body = {
                tr(
                    "On Trick 1 (except in No Trumps), players may declare suit runs (Tertsa 20, Kvarta 50, Kvinta 100 in 7-8-9-10-J-Q-K-A order) or 4-of-a-kind (Kare). Before Trick 2, runs and karés are compared separately: only the team with the highest combination in each group scores!",
                    "На първата ръка (без Без коз) се обявяват поредици от една боя (Терца 20, Кварта 50, Квинта 100 в ред 7-8-9-10-J-Q-K-A) или четири еднакви (Каре). Преди втората ръка поредиците и каретата се сравняват отделно: точки взима само отборът с по-силната комбинация в групата!",
                )
            },
            visualAid = VisualAid.DECLARATIONS_TABLE,
            action = TutorialAction.InfoOnly,
        ),
        TutorialStep(
            id = "decl_tierce",
            chapter = TutorialChapter.DECLARATIONS,
            title = { tr("Declaring on Trick 1", "Обявяване на първа ръка") },
            body = {
                tr(
                    "Hearts (♥) are trump and it's Trick 1. Check your hand: 10♠-J♠-Q♠ forms a Tierce (+20 pts)! Sequences always follow natural card order (7-8-9-10-J-Q-K-A). Declare your Tierce now.",
                    "Купата (♥) е коз и е първа ръка. Погледнете картите си: 10♠-J♠-Q♠ образуват Терца (+20 т.)! Поредиците винаги са в естествения ред (7-8-9-10-J-Q-K-A). Обявете терцата сега.",
                )
            },
            contract = 3,
            contractSeat = 0,
            first = 0,
            hand = listOf(TutCards.H9, TutCards.HK, TutCards.HQ, TutCards.S10, TutCards.SJ, TutCards.SQ, TutCards.C8, TutCards.D7),
            handCounts = listOf(8, 8, 8, 8),
            action = TutorialAction.MakeDeclaration(
                offered = listOf(Offered(2, listOf(TutCards.S10, TutCards.SJ, TutCards.SQ))),
                mustIncludeIndices = setOf(0),
                wrongFeedback = {
                    tr(
                        "Make sure Tierce (10♠-J♠-Q♠) is checked before tapping Declare — otherwise you give up 20 free points!",
                        "Уверете се, че Терца (10♠-J♠-Q♠) е отметната, преди да натиснете Обяви — иначе изпускате 20 точки!",
                    )
                },
                successFeedback = {
                    tr(
                        "Declared! Everyone hears \"Tierce\" (20 pts), though opponents don't see which cards you hold.",
                        "Обявено! Всички чуват „Терца“ (20 т.), но противниците не знаят кои точно са картите ви.",
                    )
                },
            ),
        ),
        TutorialStep(
            id = "decl_belot",
            chapter = TutorialChapter.DECLARATIONS,
            title = { tr("Claiming Belot (+20)", "Обявяване на Белот (+20)") },
            body = {
                tr(
                    "Holding both K and Q of the trump suit (or any suit in All Trumps) lets you claim Belot (+20 pts, never cancelled!). Play K♥ or Q♥ while holding the other, and confirm Belot. Note: Belot cannot be claimed when that card is your only legal move!",
                    "Когато държите K и Q от козовата боя (или от коя да е боя при Всичко коз), можете да обявите Белот (+20 т., никога не се изчиства!). Изиграйте K♥ или Q♥, докато държите другата, и потвърдете Белот. Важно: Белот не може да се обяви, ако картата е единственият ви ход!",
                )
            },
            contract = 3,
            contractSeat = 0,
            first = 0,
            hand = listOf(TutCards.HK, TutCards.HQ, TutCards.SA, TutCards.C10),
            handCounts = listOf(4, 4, 4, 4),
            action = TutorialAction.PlayCard(
                accepted = setOf(TutCards.HK, TutCards.HQ),
                best = TutCards.HK,
                requireBelot = true,
                followUp = listOf(1 to TutCards.H7, 2 to TutCards.HJ, 3 to TutCards.H8),
                winnerSeat = 2,
                wrongFeedback = { card ->
                    when (card) {
                        -1 -> tr(
                            "Remember to choose \"Belot (+20)\" in the prompt so you don't miss the 20-point bonus!",
                            "Не забравяйте да изберете „Белот (+20)“, за да не изпуснете бонуса от 20 точки!",
                        )
                        else -> tr(
                            "Play K♥ or Q♥ while holding the other to trigger Belot (+20)!",
                            "Изиграйте K♥ или Q♥, докато държите другата, за да обявите Белот (+20)!",
                        )
                    }
                },
                successFeedback = { card ->
                    tr(
                        "Belot! Playing ${cardLabel(card)} while holding the other scores +20 guaranteed points — and Partner takes the trick with J♥!",
                        "Белот! Изиграването на ${cardLabel(card)} с другата карта в ръка носи сигурни +20 точки, а партньорът взима ръката с J♥!",
                    )
                },
            ),
        ),

        // ---------------- Chapter 6: Scoring & 151 ----------------
        TutorialStep(
            id = "scoring_overview",
            chapter = TutorialChapter.SCORING,
            title = { tr("Scoring & Winning at 151", "Точкуване и победа на 151") },
            body = {
                tr(
                    "Raw points = card points + 10 for the last trick + declarations (×2 in No Trumps, +90 for taking all 8 tricks — Kapo). Raw points convert to game points (~1/10): 16 per Suit deal, 26 in AT/NT. Fail your contract (Vatre!) and opponents take all points. First to 151 (not on Kapo) wins!",
                    "Точките на раздавка = точки от карти + 10 за последна ръка + обявявания (×2 при Без коз, +90 за Капо — всички 8 ръце). Превръщат се в игрови точки (~1/10): 16 на боя, 26 при ВК/БК. При „вътре“ противниците взимат всичко. Първият с 151+ точки (без Капо) печели!",
                )
            },
            visualAid = VisualAid.SCORING_SUMMARY,
            action = TutorialAction.InfoOnly,
        ),
        TutorialStep(
            id = "scoring_quiz",
            chapter = TutorialChapter.SCORING,
            title = { tr("Quick Scoring Check: \"Inside!\"", "Бърза проверка: „Вътре!“") },
            body = {
                tr(
                    "Your team bid ♠ Spades (not doubled), and there were no declarations. After 8 tricks, raw totals are Us: 74, Them: 88. How many game points does each team record?",
                    "Вашият отбор обяви ♠ Пика (без контра), без обявявания. След 8-те ръце суровите точки са Ние: 74, Вие: 88. Колко игрови точки записва всеки отбор?",
                )
            },
            contract = 4,
            contractSeat = 0,
            cardPtsUs = 74,
            cardPtsThem = 88,
            scoreUs = 64,
            scoreThem = 58,
            action = TutorialAction.Quiz(
                options = listOf(
                    QuizOption(
                        id = "split",
                        label = { tr("Us: 7  ·  Them: 9", "Ние: 7  ·  Вие: 9") },
                        correct = false,
                        feedback = {
                            tr(
                                "Close, but you were the declaring team and scored LESS (74 < 88)! You are \"inside\" (вътре), so opponents take all points.",
                                "Близо, но вие обявихте играта и имате ПО-МАЛКО (74 < 88)! „Вътре“ сте и противниците взимат всички точки.",
                            )
                        },
                    ),
                    QuizOption(
                        id = "inside",
                        label = { tr("Us: 0  ·  Them: 16 (Contract failed)", "Ние: 0  ·  Вие: 16 (Вътре)") },
                        correct = true,
                        feedback = {
                            tr(
                                "Spot on! Since 74 < 88, the declaring team scores 0 and the defenders take all 162 raw points → 16 game points!",
                                "Точно! Понеже 74 < 88, обявилият отбор получава 0, а защитата взима всички 162 точки → 16 игрови точки!",
                            )
                        },
                    ),
                    QuizOption(
                        id = "hanging",
                        label = { tr("Us: 0  ·  Them: 8 (8 hanging)", "Ние: 0  ·  Вие: 8 (8 висящи)") },
                        correct = false,
                        feedback = {
                            tr(
                                "Points only hang on an exact TIE (81–81). Here Them won outright (88 > 74), so they score all 16 points right away.",
                                "Точки висят само при точно РАВЕНСТВО (81–81). Тук противниците имат повече (88 > 74) и взимат всички 16 точки веднага.",
                            )
                        },
                    ),
                ),
            ),
        ),

        // ---------------- Chapter 7: Guided Mini-Deal ----------------
        TutorialStep(
            id = "practice_bid",
            chapter = TutorialChapter.PRACTICE,
            title = { tr("Mini-Deal (1/4): Bid Your Hand", "Упражнение (1/4): Обявете игра") },
            body = {
                tr(
                    "Let's put everything together in a 4-trick mini-deal! Everyone else passed. With J♥-K♥-Q♥ (a trump Tierce + Belot!) and A♠, bid ♥ Hearts.",
                    "Да съберем всичко научено в кратка раздавка от 4 ръце! Всички пасуваха. С J♥-K♥-Q♥ (козова терца + белот!) и A♠ обявете ♥ Купа.",
                )
            },
            first = 1,
            hand = listOf(TutCards.HJ, TutCards.HK, TutCards.HQ, TutCards.SA),
            handCounts = listOf(4, 4, 4, 4),
            bubbles = mapOf(
                1 to listOf { Bubble(bidLabel(0)) },
                2 to listOf { Bubble(bidLabel(0)) },
                3 to listOf { Bubble(bidLabel(0)) },
            ),
            action = TutorialAction.MakeBid(
                legalBids = setOf(0, 1, 2, 3, 4, 5, 6),
                accepted = setOf(3),
                best = 3,
                afterContract = 3,
                afterContractSeat = 0,
                wrongFeedback = {
                    tr("You have J-K-Q of ♥ Hearts (including Belot!) — bid ♥ Hearts.", "Имате J-K-Q ♥ Купа (включително Белот!) — обявете ♥ Купа.")
                },
                successFeedback = {
                    tr("♥ Hearts is set! Now let's declare our Trick-1 combination.", "♥ Купа е обявена! Сега нека обявим комбинацията си на първа ръка.")
                },
            ),
        ),
        TutorialStep(
            id = "practice_declare",
            chapter = TutorialChapter.PRACTICE,
            title = { tr("Mini-Deal (2/4): Declare Tierce", "Упражнение (2/4): Обявете Терца") },
            body = {
                tr(
                    "Before playing Trick 1, declare your Q♥-K♥-J♥ sequence (Tierce, +20 pts)!",
                    "Преди първата карта обявете поредицата Q♥-K♥-J♥ (Терца, +20 т.)!",
                )
            },
            contract = 3,
            contractSeat = 0,
            first = 0,
            hand = listOf(TutCards.HJ, TutCards.HK, TutCards.HQ, TutCards.SA),
            handCounts = listOf(4, 4, 4, 4),
            action = TutorialAction.MakeDeclaration(
                offered = listOf(Offered(2, listOf(TutCards.HJ, TutCards.HQ, TutCards.HK))),
                mustIncludeIndices = setOf(0),
                wrongFeedback = {
                    tr("Keep Tierce checked and tap Declare so you earn +20 points!", "Оставете Терца отметната и натиснете Обяви за +20 точки!")
                },
                successFeedback = {
                    tr("Tierce (+20) declared! Lead Trick 1 next.", "Терца (+20) обявена! Сега сте на ход за първата ръка.")
                },
            ),
        ),
        TutorialStep(
            id = "practice_trick1",
            chapter = TutorialChapter.PRACTICE,
            title = { tr("Mini-Deal (3/4): Pull Enemy Trumps", "Упражнение (3/4): Изтеглете козовете") },
            body = {
                tr(
                    "You lead Trick 1 in ♥ Hearts. Lead your strongest trump (J♥) to draw out the opponents' trumps and win a big trick!",
                    "Водите първата ръка на ♥ Купа. Тръгнете с най-силния коз (J♥), за да изтеглите козовете на противниците!",
                )
            },
            contract = 3,
            contractSeat = 0,
            first = 0,
            hand = listOf(TutCards.HJ, TutCards.HK, TutCards.HQ, TutCards.SA),
            handCounts = listOf(4, 4, 4, 4),
            bubbles = mapOf(HUMAN to listOf { Bubble(declarationName(2)) }),
            action = TutorialAction.PlayCard(
                accepted = setOf(TutCards.HJ),
                best = TutCards.HJ,
                followUp = listOf(1 to TutCards.H7, 2 to TutCards.H8, 3 to TutCards.H10),
                winnerSeat = 0,
                wrongFeedback = {
                    tr("Pull trumps first by leading the top trump J♥!", "Изтеглете козовете първо с най-силния коз J♥!")
                },
                successFeedback = {
                    tr(
                        "J♥ wins 30 points (J♥ + 7♥ + 8♥ + 10♥) and pulls three enemy/partner trumps!",
                        "J♥ печели 30 точки (J♥ + 7♥ + 8♥ + 10♥) и изчиства три коза от масата!",
                    )
                },
            ),
        ),
        TutorialStep(
            id = "practice_trick2",
            chapter = TutorialChapter.PRACTICE,
            title = { tr("Mini-Deal (4/4): Belot & Draw 9♥", "Упражнение (4/4): Белот и 9♥") },
            body = {
                tr(
                    "You lead again! Play K♥ (or Q♥) and claim Belot (+20). East still holds 9♥, so playing a trump draws out the very last enemy trump!",
                    "Пак сте на ход! Изиграйте K♥ (или Q♥) и обявете Белот (+20). Изток още пази 9♥, така че ще извадите и последния им коз!",
                )
            },
            contract = 3,
            contractSeat = 0,
            first = 0,
            cardPtsUs = 30,
            hand = listOf(TutCards.HK, TutCards.HQ, TutCards.SA),
            handCounts = listOf(3, 3, 3, 3),
            action = TutorialAction.PlayCard(
                accepted = setOf(TutCards.HK, TutCards.HQ),
                best = TutCards.HK,
                requireBelot = true,
                followUp = listOf(1 to TutCards.H9, 2 to TutCards.HA, 3 to TutCards.S7),
                winnerSeat = 1,
                wrongFeedback = { card ->
                    if (card == -1) {
                        tr("Claim \"Belot (+20)\" so your team gets the 20-point bonus!", "Изберете „Белот (+20)“, за да вземете бонуса от 20 точки!")
                    } else {
                        tr("Play K♥ or Q♥ to claim Belot and pull East's 9♥!", "Изиграйте K♥ или Q♥, за да обявите Белот и да извадите 9♥ на Изток!")
                    }
                },
                successFeedback = {
                    tr(
                        "Belot (+20)! East had to spend 9♥ to win the trick — no enemy trumps remain!",
                        "Белот (+20)! Изток похарчи 9♥, за да вземе ръката — противниците вече нямат козове!",
                    )
                },
            ),
        ),
        TutorialStep(
            id = "practice_trick3",
            chapter = TutorialChapter.PRACTICE,
            title = { tr("Ruff East's Ace!", "Цакнете Асото на Изток!") },
            body = {
                tr(
                    "East leads A♣ and West can't win it. You are void in Clubs — ruff with your last trump to steal East's Ace and Partner's 10♣!",
                    "Изток тръгва с A♣. Нямате спатии — цакнете с последния си коз, за да приберете Асото на Изток и 10♣ на партньора!",
                )
            },
            contract = 3,
            contractSeat = 0,
            first = 1,
            cardPtsUs = 30,
            cardPtsThem = 29,
            hand = listOf(TutCards.HQ, TutCards.SA),
            handCounts = listOf(2, 1, 1, 1),
            trickCards = listOf(TutCards.CA, TutCards.C10, TutCards.CK),
            trickSeats = listOf(1, 2, 3),
            action = TutorialAction.PlayCard(
                accepted = setOf(TutCards.HQ),
                best = TutCards.HQ,
                wrongFeedback = { tr("Ruff with your remaining trump!", "Цакнете с последния си коз!") },
                successFeedback = { tr("Ruffed!", "Цакано!") },
            ),
        ),
        TutorialStep(
            id = "practice_trick4",
            chapter = TutorialChapter.PRACTICE,
            title = { tr("Finish with the Last Trick!", "Последна ръка с Асо пика!") },
            body = {
                tr(
                    "One card left! Play A♠ to sweep the final trick and claim the +10 Last Trick bonus!",
                    "Остава последна карта! Изиграйте A♠, за да вземете последната ръка и бонуса от +10 точки!",
                )
            },
            contract = 3,
            contractSeat = 0,
            first = 0,
            cardPtsUs = 58,
            cardPtsThem = 29,
            hand = listOf(TutCards.SA),
            handCounts = listOf(1, 1, 1, 1),
            action = TutorialAction.PlayCard(
                accepted = setOf(TutCards.SA),
                best = TutCards.SA,
                followUp = listOf(1 to TutCards.SK, 2 to TutCards.S10, 3 to TutCards.S8),
                winnerSeat = 0,
                wrongFeedback = { tr("Play A♠!", "Изиграйте A♠!") },
                successFeedback = {
                    tr(
                        "A♠ sweeps the last trick (+25 card pts + 10 last trick bonus)!",
                        "A♠ взима последната ръка (+25 т. от карти + 10 т. за последна ръка)!",
                    )
                },
            ),
        ),
        TutorialStep(
            id = "practice_complete",
            chapter = TutorialChapter.PRACTICE,
            title = { tr("Nazdrave! Tutorial Complete!", "Наздраве! Урокът е завършен!") },
            body = {
                tr(
                    "You mastered the cards, bidding, ruffing, All/No Trumps, declarations, Belot, and scoring — and made your ♥ Hearts contract! Ready for a real table against the bots?",
                    "Овладяxте картите, обявяването, цакането, Всичко/Без коз, комбинациите, белота и точкуването — и изкарахте играта ♥ Купа! Готови ли сте за истинска маса срещу ботовете?",
                )
            },
            contract = 3,
            contractSeat = 0,
            cardPtsUs = 83,
            cardPtsThem = 29,
            visualAid = VisualAid.PRACTICE_COMPLETE,
            action = TutorialAction.InfoOnly,
        ),
    )
}

/**
 * Interactive state machine for the Belot tutorial. Drives one step at a time,
 * evaluates taps/bids/declarations/quizzes, shows feedback & hints, and keeps
 * track of completed steps across chapters.
 */
class TutorialState(initialStep: Int = 0) {
    var stepIndex by mutableStateOf(initialStep.coerceIn(0, BelotTutorialCurriculum.count - 1))
        private set
    var practiceBelotCard by mutableStateOf(TutCards.HK)
        private set
    var completed by mutableStateOf(false)
        private set
    var feedback by mutableStateOf("")
        private set
    var feedbackPositive by mutableStateOf(false)
        private set
    var hintShown by mutableStateOf(false)
        private set
    var wrongAttempts by mutableStateOf(0)
        private set
    var pendingBelotCard by mutableStateOf<Int?>(null)
        private set
    var cheers by mutableStateOf(0)
        private set
    var currentHand by mutableStateOf<List<Int>>(emptyList())
        private set
    var currentHandCounts by mutableStateOf(List(4) { 0 })
        private set
    var playedTrickCards by mutableStateOf<List<Int>>(emptyList())
        private set
    var playedTrickSeats by mutableStateOf<List<Int>>(emptyList())
        private set
    var currentBubbles by mutableStateOf<Map<Int, List<() -> Bubble>>>(emptyMap())
        private set
    var currentContract by mutableStateOf(0)
        private set
    var currentDoubling by mutableStateOf(0)
        private set
    var currentContractSeat by mutableStateOf(-1)
        private set
    var selectedQuizId by mutableStateOf<String?>(null)
        private set
    var completedSteps by mutableStateOf<Set<String>>(emptySet())
        private set

    val totalSteps: Int get() = BelotTutorialCurriculum.count
    val step: TutorialStep get() = BelotTutorialCurriculum.stepAt(stepIndex, practiceBelotCard)
    val canGoNext: Boolean get() = stepIndex < totalSteps - 1 && (completed || step.action is TutorialAction.InfoOnly)
    val canGoPrev: Boolean get() = stepIndex > 0

    init {
        loadStep(stepIndex)
    }

    fun goTo(index: Int) {
        val target = index.coerceIn(0, totalSteps - 1)
        stepIndex = target
        loadStep(target)
    }

    fun next() {
        if (stepIndex < totalSteps - 1) goTo(stepIndex + 1)
    }

    fun prev() {
        if (stepIndex > 0) goTo(stepIndex - 1)
    }

    fun jumpToChapter(chapter: TutorialChapter) {
        goTo(BelotTutorialCurriculum.firstIndexOf(chapter))
    }

    fun restart() {
        practiceBelotCard = TutCards.HK
        completedSteps = emptySet()
        goTo(0)
    }

    fun toggleHint() {
        hintShown = !hintShown
    }

    fun isChapterCompleted(chapter: TutorialChapter): Boolean {
        val ids = BelotTutorialCurriculum.indicesOf(chapter).map { BelotTutorialCurriculum.stepAt(it, practiceBelotCard).id }
        return ids.isNotEmpty() && ids.all { it in completedSteps }
    }

    private fun loadStep(index: Int) {
        val s = BelotTutorialCurriculum.stepAt(index, practiceBelotCard)
        completed = s.action is TutorialAction.InfoOnly
        if (s.action is TutorialAction.InfoOnly) completedSteps = completedSteps + s.id
        feedback = ""
        feedbackPositive = false
        hintShown = false
        wrongAttempts = 0
        pendingBelotCard = null
        currentHand = sortHand(s.hand, s.contract)
        currentHandCounts = s.handCounts
        playedTrickCards = s.trickCards
        playedTrickSeats = s.trickSeats
        currentBubbles = s.bubbles
        currentContract = s.contract
        currentDoubling = s.doubling
        currentContractSeat = s.contractSeat
        selectedQuizId = null
        if (s.id == "practice_complete") cheers++
    }

    fun onCardTap(card: Int) {
        val act = step.action as? TutorialAction.PlayCard ?: return
        if (completed || pendingBelotCard != null) return
        if (card !in currentHand) return
        if (act.requireBelot && card in act.accepted) {
            pendingBelotCard = card
            return
        }
        resolvePlay(card, act)
    }

    fun onConfirmBelot(claim: Boolean) {
        val card = pendingBelotCard ?: return
        val act = step.action as? TutorialAction.PlayCard ?: return
        pendingBelotCard = null
        if (!claim) {
            recordWrong(act.wrongFeedback(-1))
            return
        }
        if (step.id == "practice_trick2") {
            practiceBelotCard = card
        }
        currentBubbles = currentBubbles + (HUMAN to (currentBubbles[HUMAN].orEmpty() + { Bubble(declarationName(1)) }))
        cheers++
        resolvePlay(card, act)
    }

    fun onCancelBelot() {
        pendingBelotCard = null
    }

    private fun resolvePlay(card: Int, act: TutorialAction.PlayCard) {
        if (card !in act.accepted) {
            recordWrong(act.wrongFeedback(card))
            return
        }
        currentHand = currentHand.filter { it != card }
        val newCards = playedTrickCards + card
        val newSeats = playedTrickSeats + HUMAN
        val fullCards = newCards + act.followUp.map { it.second }
        val fullSeats = newSeats + act.followUp.map { it.first }
        playedTrickCards = fullCards
        playedTrickSeats = fullSeats
        val nextCounts = currentHandCounts.toMutableList()
        nextCounts[HUMAN] = currentHand.size
        act.followUp.forEach { (seat, _) ->
            if (seat in 1..3 && nextCounts[seat] > 0) nextCounts[seat] = nextCounts[seat] - 1
        }
        currentHandCounts = nextCounts
        markSuccess(act.successFeedback(card))
    }

    fun onBidTap(bid: Int) {
        val act = step.action as? TutorialAction.MakeBid ?: return
        if (completed || bid !in act.legalBids) return
        if (bid !in act.accepted) {
            recordWrong(act.wrongFeedback(bid))
            return
        }
        val suit = if (bid in 1..4) bid - 1 else null
        currentBubbles = currentBubbles + (HUMAN to listOf { Bubble(bidLabel(bid), loud = bid >= 7, suit = suit) })
        if (act.afterContract > 0) currentContract = act.afterContract
        if (act.afterDoubling > 0) currentDoubling = act.afterDoubling
        if (act.afterContractSeat >= 0) currentContractSeat = act.afterContractSeat
        if (act.dealExtraCards.isNotEmpty()) {
            currentHand = sortHand(currentHand + act.dealExtraCards, currentContract)
            currentHandCounts = listOf(8, 8, 8, 8)
        }
        markSuccess(act.successFeedback(bid))
    }

    fun onDeclareSubmit(mask: Int) {
        val act = step.action as? TutorialAction.MakeDeclaration ?: return
        if (completed) return
        val ok = act.mustIncludeIndices.all { idx -> (mask and (1 shl idx)) != 0 }
        if (!ok) {
            recordWrong(act.wrongFeedback())
            return
        }
        val names = act.offered.indices
            .filter { idx -> (mask and (1 shl idx)) != 0 }
            .map { idx -> { Bubble(declarationName(act.offered[idx].type)) } }
        currentBubbles = currentBubbles + (HUMAN to names)
        markSuccess(act.successFeedback())
    }

    fun onQuizSelect(optionId: String) {
        val act = step.action as? TutorialAction.Quiz ?: return
        val opt = act.options.firstOrNull { it.id == optionId } ?: return
        selectedQuizId = optionId
        if (!opt.correct) {
            recordWrong(opt.feedback())
            return
        }
        markSuccess(opt.feedback())
    }

    private fun recordWrong(msg: String) {
        wrongAttempts++
        if (wrongAttempts >= 2) hintShown = true
        feedbackPositive = false
        feedback = msg
    }

    private fun markSuccess(msg: String) {
        completed = true
        hintShown = false
        completedSteps = completedSteps + step.id
        feedbackPositive = true
        feedback = msg
    }
}
