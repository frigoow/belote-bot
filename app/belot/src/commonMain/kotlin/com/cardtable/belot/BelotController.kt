package com.cardtable.belot

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.cardtable.platform.AppConfig
import com.cardtable.platform.JsonFiles
import com.cardtable.platform.Lang
import com.cardtable.platform.ProfileStore
import com.cardtable.platform.SaveStore
import com.cardtable.platform.Stats
import com.cardtable.platform.StatsStore
import com.cardtable.platform.Worker
import com.cardtable.platform.optArray
import com.cardtable.platform.optBoolean
import com.cardtable.platform.optInt
import com.cardtable.platform.optString
import com.cardtable.platform.themeById
import com.cardtable.platform.tr
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import kotlin.math.exp
import kotlin.random.Random
import kotlin.time.TimeMark
import kotlin.time.TimeSource

/** A speech bubble at a seat: what was said, and whether it is a bid that raises the stakes. */
data class Bubble(val text: String, val loud: Boolean = false, val suit: Int? = null)

/**
 * The Belot table on screen. The engine is the referee; this class runs the
 * table around it on the main thread: it shows the engine's public record
 * (bids, declarations, cards) one entry at a time, waits for the player's
 * choices, lets the bots think on the worker (on a copy of the game), holds
 * each finished trick for a moment, and keeps the profiles, statistics,
 * settings, hints and the saved game.
 */
class BelotController(private val platform: BelotPlatform) : AutoCloseable {
    private val storage = platform.storage
    // Bulgarian Mehana theme first; the language follows the device until the player picks one
    private val profileStore = ProfileStore(storage, defaultLanguage = if (platform.systemLanguage == "bg") "bg" else "en",
        defaultBot = 2, defaultTheme = "mehana")
    init { Lang.code = if (profileStore.language == "en") "en" else "bg" }
    private var saves = SaveStore(storage, profileStore.activeId)
    private var statsStore = newStatsStore(profileStore.activeId)
    private fun newStatsStore(id: String) = StatsStore(storage, id, platform.epochMillis)
    private var recentDealsStore = RecentDealsStore(storage, profileStore.activeId)

    private val worker = Worker()
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private var director: Job? = null
    private var game: BelotGame? = null
    /** The deal (dealNo, match) whose result is in the statistics. */
    private var recordedDeal = -1

    // ---- what the screen shows ------------------------------------------------
    var inGame by mutableStateOf(false); private set
    var inTutorial by mutableStateOf(false); private set
    /** The engine's view of seat 0, as far as the screen has caught up with it. */
    var view by mutableStateOf<BelotView?>(null); private set
    /** Log entries of [view] already on screen. */
    private var shown = 0
    var hand by mutableStateOf<List<Int>>(emptyList()); private set
    var handCounts by mutableStateOf(List(4) { 0 }); private set
    /** The cards on the table and who played them. */
    var trickCards by mutableStateOf<List<Int>>(emptyList()); private set
    var trickSeats by mutableStateOf<List<Int>>(emptyList()); private set
    /** The finished trick's cards sweep towards this seat (-1: not now). */
    var collectTo by mutableStateOf(-1); private set
    var lastTrickCards by mutableStateOf<List<Int>>(emptyList()); private set
    var lastTrickSeats by mutableStateOf<List<Int>>(emptyList()); private set
    var lastTrickWinner by mutableStateOf(-1); private set
    var bubbles by mutableStateOf<Map<Int, List<Bubble>>>(emptyMap()); private set
    var reactions by mutableStateOf<Map<Int, String>>(emptyMap()); private set
    /** Increments on team celebrations (Belot declaration, winning a deal) to trigger the table toast animation. */
    var cheers by mutableStateOf(0); private set
    var message by mutableStateOf(""); private set
    /** What the player may do now (empty: not their turn, or the screen is still catching up). */
    var legal by mutableStateOf<List<Int>>(emptyList()); private set
    /** What the player is asked now (bid, declare, play), or null: drives the prompts and the hand. */
    var asking by mutableStateOf<Phase?>(null); private set
    /** The move asked for is the only one possible (the engine already made it): no hint. */
    var forced by mutableStateOf(false); private set
    /** The deal is over and on screen: the score sheet is up. */
    var dealOver by mutableStateOf(false); private set
    var hints by mutableStateOf<Map<Int, Float>>(emptyMap()); private set
    var hintPick by mutableStateOf<Int?>(null); private set
    var thinkingHint by mutableStateOf(false); private set
    var showOpenCards by mutableStateOf(false); private set
    var botNames by mutableStateOf(AppConfig.botNames.take(3)); private set
    /** In MANUAL declare mode: user tapped the in-game Declare button on Trick 1. */
    var manualDeclareOpen by mutableStateOf(false); private set
    /** In MANUAL declare mode: user armed Belot before playing K or Q. */
    var belotArmed by mutableStateOf(false); private set
    /** In PROMPT declare mode: card waiting for the Belot yes/no confirmation prompt. */
    var pendingBelotCard by mutableStateOf<Int?>(null); private set
    /** In MANUAL declare mode: card tapped directly on Trick 1 (skips unpressed declarations). */
    private var queuedPlayCard: Int? = null

    // ---- profile and settings ---------------------------------------------------
    var stats by mutableStateOf(statsStore.load()); private set
    var recentDeals by mutableStateOf(recentDealsStore.load()); private set
    var profiles by mutableStateOf(profileStore.profiles); private set
    var profileName by mutableStateOf(profileStore.active.name); private set
    var activeProfileId by mutableStateOf(profileStore.activeId); private set
    var fourColor by mutableStateOf(profileStore.fourColor); private set
    var smileys by mutableStateOf(profileStore.smileys); private set
    var animations by mutableStateOf(profileStore.animations); private set
    var theme by mutableStateOf(themeById(profileStore.theme)); private set
    var level by mutableStateOf(profileStore.botSetting.coerceIn(0, BOT_LEVELS - 1)); private set
    var english by mutableStateOf(Lang.code == "en"); private set
    // Belot's own settings, beside the shared profile file
    private val settingsFiles = JsonFiles(storage)
    private val initialSettings = settingsFiles.read(SETTINGS)
    /** Play drawn clockwise (the next player on the left); the Bulgarian default is counter-clockwise. */
    var clockwise by mutableStateOf(initialSettings?.optBoolean("clockwise") ?: false); private set
    /** How declarations (terca/kvarta/kvinta/kare and belot) are handled: PROMPT by default. */
    var declareMode by mutableStateOf(DeclareMode.fromId(initialSettings?.optString("declareMode"))); private set
    var savedGame by mutableStateOf(saveSummary()); private set
    /** The bots' thinking time over their recent real decisions (ms). */
    var botMsMean by mutableStateOf<Long?>(null); private set
    private val botMs = ArrayDeque<Long>()

    private fun reloadProfile() {
        saves = SaveStore(storage, profileStore.activeId)
        statsStore = newStatsStore(profileStore.activeId)
        recentDealsStore = RecentDealsStore(storage, profileStore.activeId)
        stats = statsStore.load(); recentDeals = recentDealsStore.load(); savedGame = saveSummary()
        profiles = profileStore.profiles; profileName = profileStore.active.name
        activeProfileId = profileStore.activeId
    }
    fun selectProfile(id: String) { lobby(); profileStore.select(id); reloadProfile() }
    fun createProfile(name: String) { lobby(); profileStore.create(name); reloadProfile() }
    fun renameProfile(id: String, name: String) { profileStore.rename(id, name); reloadProfile() }
    fun deleteProfile(id: String) {
        lobby()
        storage.delete(RecentDealsStore.fileName(id))
        profileStore.delete(id)
        reloadProfile()
    }
    fun resetStats() {
        storage.delete("stats_${profileStore.activeId}.json")
        recentDealsStore.clear()
        stats = statsStore.load()
        recentDeals = emptyList()
    }
    fun setFourColorDeck(on: Boolean) { profileStore.setFourColor(on); fourColor = on }
    fun chooseTheme(id: String) { profileStore.setTheme(id); theme = themeById(id) }
    fun enableAnimations(on: Boolean) { profileStore.setAnimations(on); animations = on }
    fun enableSmileys(on: Boolean) { profileStore.setSmileys(on); smileys = on; if (!on) reactions = emptyMap() }
    fun chooseLevel(l: Int) {
        if (l !in 0 until BOT_LEVELS) return
        profileStore.setBotSetting(l); level = l; botMs.clear(); botMsMean = null
    }
    fun chooseEnglish(on: Boolean) {
        profileStore.setLanguage(if (on) "en" else "bg"); Lang.code = if (on) "en" else "bg"; english = on
        savedGame = saveSummary()
    }
    private fun saveSettings() {
        runCatching {
            settingsFiles.write(SETTINGS, buildJsonObject {
                put("clockwise", clockwise)
                put("declareMode", declareMode.id)
            })
        }
    }
    fun chooseClockwise(on: Boolean) { clockwise = on; saveSettings() }
    fun chooseDeclareMode(mode: DeclareMode) {
        declareMode = mode
        manualDeclareOpen = false
        belotArmed = false
        pendingBelotCard = null
        saveSettings()
    }
    fun toggleOpenCards() { showOpenCards = !showOpenCards }
    fun openHand(seat: Int): Long = game?.hand(seat) ?: 0L

    fun seatName(seat: Int) = if (seat == HUMAN) tr("You", "Вие") else displayName(botNames[seat - 1])

    // ---- starting, resuming, leaving ----------------------------------------------
    fun openTutorial() { inTutorial = true }
    fun closeTutorial() { inTutorial = false }

    fun start(match: Boolean) {
        inTutorial = false
        stop()
        saves.clear()
        botNames = AppConfig.botNames.shuffled().take(3)
        val g = platform.engine.newGame(Random.nextLong(), match)
        begin(g, fresh = true)
    }

    fun restart() { val match = view?.match ?: true; start(match) }

    /** Continue the saved game; false if there is none or it cannot be read. */
    fun resume(): Boolean {
        val j = saves.read() ?: return false
        val g = platform.engine.load(j.optString("engine"))
        if (g == null) {
            saves.clear(); savedGame = null
            message = tr("The saved game could not be restored.", "Записаната игра не можа да бъде възстановена.")
            return false
        }
        inTutorial = false
        stop()
        j.optArray("names")?.let { a -> if (a.size == 3) botNames = List(3) { a[it].jsonPrimitive.content } }
        begin(g, fresh = false)
        return true
    }

    fun lobby() {
        stop()
        inGame = false
        savedGame = saveSummary()
    }

    private fun stop() {
        director?.cancel(); director = null
        pendingHuman?.cancel(); pendingHuman = null
        pendingNext?.cancel(); pendingNext = null
        val g = game; game = null
        // a bot or hint in flight still uses its own copy; the game itself is ours
        g?.close()
        clearTable()
    }

    private fun clearTable() {
        recordedDeal = -1
        view = null; shown = 0; hand = emptyList(); handCounts = List(4) { 0 }
        trickCards = emptyList(); trickSeats = emptyList(); collectTo = -1
        lastTrickCards = emptyList(); lastTrickSeats = emptyList(); lastTrickWinner = -1
        bubbles = emptyMap(); reactions = emptyMap(); legal = emptyList(); asking = null; forced = false; dealOver = false
        manualDeclareOpen = false; belotArmed = false; pendingBelotCard = null; queuedPlayCard = null
        hints = emptyMap(); hintPick = null; thinkingHint = false
        turnHint = null; turnHintPhase = null; turnHintCounted = false
        lastResolvedHint = null; lastResolvedHintPhase = null
        turnHintWaitMs = 0L; turnHintWaitStart = null; lastThinkMs = -1L
        dealHangingBefore = 0; dealHintFollowed = false; dealHintOverridden = false
        dealThinkCs = 0; dealThinkCount = 0
    }

    private fun begin(g: BelotGame, fresh: Boolean) {
        game = g
        inGame = true
        val v = BelotView.parse(g.viewJson(HUMAN))
        if (!fresh) {
            // a resumed deal: what was played is on the table already, without replaying it
            shown = v.log.size
            view = v
            restoreTable(v)
            // a finished deal in the save was already in the statistics
            if (v.phase == Phase.DEAL_OVER || v.phase == Phase.GAME_OVER) recordedDeal = v.dealNo * 2 + (if (v.match) 1 else 0)
        }
        director = scope.launch { direct() }
    }

    // ---- the table: the referee's record, one entry at a time ------------------------

    private var pendingHuman: CompletableDeferred<Int>? = null
    /** When the last move appeared on screen: each bot move follows it after at least BOT_MOVE_MS. */
    private var lastShown = TimeSource.Monotonic.markNow()
    /** The action the player chose last, until the record shows it. */
    private var chosenByHuman: Int? = null
    private var pendingNext: CompletableDeferred<Unit>? = null
    /** The five cards held during the auction (the last three come after it). */
    private var hand5: List<Int>? = null
    private var turnHint: Hint? = null
    private var turnHintPhase: Phase? = null
    private var turnHintCounted = false
    private var lastResolvedHint: Hint? = null
    private var lastResolvedHintPhase: Phase? = null
    private var dealHangingBefore = 0
    private var dealHintFollowed = false
    private var dealHintOverridden = false
    private var turnHintWaitMs = 0L
    private var turnHintWaitStart: TimeMark? = null
    private var lastThinkMs = -1L
    private var dealThinkCs = 0
    private var dealThinkCount = 0

    private suspend fun direct() {
        while (true) {
            val g = game ?: return
            val v = BelotView.parse(g.viewJson(HUMAN))
            if (v.dealNo != view?.dealNo) newDeal(v)
            view = v
            if (v.phase == Phase.BID || v.phase == Phase.PLAY) dealHangingBefore = v.hanging
            if (v.phase == Phase.BID && hand5 == null) hand5 = v.hand
            while (shown < v.log.size) {
                present(v, shown)
                shown++
            }
            refreshTable(v)
            when {
                v.phase == Phase.DEAL_OVER || v.phase == Phase.GAME_OVER -> {
                    dealFinished(v)
                    val next = CompletableDeferred<Unit>(); pendingNext = next
                    next.await(); pendingNext = null
                    if (v.phase == Phase.GAME_OVER) return
                    dealOver = false
                    if (!g.nextDeal()) return
                }
                v.toMove == HUMAN -> {
                    if (v.phase == Phase.DECLARE && declareMode == DeclareMode.AUTO) {
                        val allMask = (1 shl v.offered.size) - 1
                        val action = ACTION_DECLARE + allMask
                        chosenByHuman = action
                        g.apply(HUMAN, action)
                        persist()
                    } else if (v.phase == Phase.PLAY && queuedPlayCard != null) {
                        val card = queuedPlayCard!!
                        queuedPlayCard = null
                        val action = if (declareMode == DeclareMode.MANUAL && card in v.belotCards && !belotArmed) {
                            ACTION_PLAY_NO_BELOT + card
                        } else {
                            card
                        }
                        belotArmed = false
                        chosenByHuman = card
                        if (!g.apply(HUMAN, action)) { chosenByHuman = null; message = tr("That is not allowed now.", "Това не е позволено сега.") }
                        persist()
                    } else {
                        message = when (v.phase) {
                            Phase.BID -> tr("Your bid.", "Вашата обява.")
                            Phase.DECLARE -> if (declareMode == DeclareMode.MANUAL) tr("Your turn.", "Ваш ред.")
                                             else tr("Declare your combinations?", "Обявявате ли комбинациите си?")
                            else -> tr("Your turn.", "Ваш ред.")
                        }
                        val decisionPhase = v.phase
                        val legalCount = v.legal.size
                        val trickIndex = v.winners.size
                        val nonForcedDecision = (decisionPhase == Phase.BID || decisionPhase == Phase.PLAY) && legalCount > 1
                        val action = ask(v.phase, v.legal, forcedMove = false)
                        chosenByHuman = if (action >= ACTION_PLAY_NO_BELOT) action - ACTION_PLAY_NO_BELOT else action
                        if (!g.apply(HUMAN, action)) {
                            chosenByHuman = null; message = tr("That is not allowed now.", "Това не е позволено сега.")
                        } else if (decisionPhase == Phase.BID || decisionPhase == Phase.PLAY) {
                            val elapsedMs = lastThinkMs
                            val resolvedHint = lastResolvedHint
                            val resolvedPhase = lastResolvedHintPhase
                            stats = statsStore.update { c ->
                                recordThinkTime(c, decisionPhase, legalCount, trickIndex, elapsedMs)
                                if (nonForcedDecision) {
                                    recordHumanDecision(c, decisionPhase)
                                    if (resolvedHint != null && resolvedPhase == decisionPhase) {
                                        recordHintDecision(c, decisionPhase, resolvedHint, action)
                                    }
                                }
                            }
                            if (nonForcedDecision && elapsedMs in 0L..MAX_THINK_MS) {
                                dealThinkCs += ((elapsedMs + 5L) / 10L).toInt()
                                dealThinkCount++
                            }
                            if (nonForcedDecision && resolvedHint != null && resolvedPhase == decisionPhase) {
                                val normalized = if (action >= ACTION_PLAY_NO_BELOT) action - ACTION_PLAY_NO_BELOT else action
                                if (normalized == resolvedHint.pick) dealHintFollowed = true
                                else dealHintOverridden = true
                            }
                        }
                        persist()
                    }
                }
                else -> {
                    val seat = v.toMove
                    message = tr("${seatName(seat)} is thinking…", "${seatName(seat)} мисли…")
                    val action = think(g, seat, v.phase)
                    if (game !== g) return
                    g.apply(seat, action)
                    persist()
                }
            }
        }
    }

    /** Waits for the player's choice among [options]. */
    private suspend fun ask(phase: Phase, options: List<Int>, forcedMove: Boolean): Int {
        legal = options; asking = phase; forced = forcedMove
        lastResolvedHint = null; lastResolvedHintPhase = null
        turnHintWaitMs = 0L; turnHintWaitStart = null; lastThinkMs = -1L
        val turnStart = TimeSource.Monotonic.markNow()
        val wait = CompletableDeferred<Int>(); pendingHuman = wait
        try {
            val chosen = wait.await()
            val pendingWait = turnHintWaitStart?.elapsedNow()?.inWholeMilliseconds ?: 0L
            lastThinkMs = (turnStart.elapsedNow().inWholeMilliseconds - turnHintWaitMs - pendingWait).coerceAtLeast(0L)
            lastResolvedHint = turnHint; lastResolvedHintPhase = turnHintPhase
            return chosen
        } finally {
            pendingHuman = null; legal = emptyList(); asking = null; forced = false
            manualDeclareOpen = false; belotArmed = false; pendingBelotCard = null
            hints = emptyMap(); hintPick = null
            turnHint = null; turnHintPhase = null; turnHintCounted = false
            turnHintWaitMs = 0L; turnHintWaitStart = null
        }
    }

    /**
     * A move of the player's that the engine made because it was the only one
     * (one legal card, or nothing but pass): the table stops before it and the
     * player makes it, as with any other move.
     */
    private suspend fun confirmForced(v: BelotView, index: Int, e: LogEntry) {
        val action = when (e) { is LogEntry.Bid -> ACTION_BID + e.bid; is LogEntry.Played -> e.card; else -> return }
        if (chosenByHuman == action) { chosenByHuman = null; return }
        refreshTableUpTo(v, index)
        message = if (e is LogEntry.Bid) tr("Only Pass is possible.", "Възможно е само Пас.")
                  else tr("Your turn: only one card can be played.", "Ваш ред: може да се изиграе само една карта.")
        ask(if (e is LogEntry.Bid) Phase.BID else Phase.PLAY, listOf(action), forcedMove = true)
        if (e is LogEntry.Played) {
            val trickIdx = v.log.subList(0, index).count { it is LogEntry.Played } / 4
            val elapsedMs = lastThinkMs
            stats = statsStore.update { c -> recordThinkTime(c, Phase.PLAY, legalCount = 1, trickIndex = trickIdx, elapsedMs = elapsedMs) }
        }
    }

    /** The bot's decision on a copy, on the worker (present() paces when it appears). */
    private suspend fun think(g: BelotGame, seat: Int, phase: Phase): Int {
        val copy = g.copy()
        val t0 = TimeSource.Monotonic.markNow()
        val action = withContext(worker.dispatcher) {
            worker.lock.withLock { try { copy.botAction(seat, level, Random.nextLong()) } finally { copy.close() } }
        }
        val ms = t0.elapsedNow().inWholeMilliseconds
        if (phase == Phase.PLAY) recordBotMs(ms)
        return action
    }

    private fun recordBotMs(ms: Long) {
        botMs.addLast(ms); while (botMs.size > 24) botMs.removeFirst()
        botMsMean = botMs.sum() / botMs.size
    }

    private fun newDeal(v: BelotView) {
        shown = 0; hand5 = null; dealOver = false
        dealHangingBefore = if (v.phase != Phase.DEAL_OVER && v.phase != Phase.GAME_OVER) v.hanging else 0
        dealHintFollowed = false; dealHintOverridden = false
        dealThinkCs = 0; dealThinkCount = 0
        trickCards = emptyList(); trickSeats = emptyList(); collectTo = -1
        lastTrickCards = emptyList(); lastTrickSeats = emptyList(); lastTrickWinner = -1
        bubbles = emptyMap()
        lastShown = TimeSource.Monotonic.markNow()
        message = if (v.first == HUMAN) tr("New deal: you bid first.", "Нова раздавка: Вие обявявате първи.")
                  else tr("New deal: ${seatName(v.first)} bids first.", "Нова раздавка: ${seatName(v.first)} обявява първи.")
    }

    private fun auctionShown(v: BelotView): Boolean {
        val bids = v.log.count { it is LogEntry.Bid }
        return shown >= bids && v.phase != Phase.BID
    }

    /** The hand and the counts as far as the screen has shown the record. */
    private fun refreshTable(v: BelotView) {
        val shownLog = v.log.subList(0, shown)
        val auctionDone = auctionShown(v) || shownLog.any { it is LogEntry.Played }
        val played = shownLog.filterIsInstance<LogEntry.Played>()
        val unshownMine = v.log.subList(shown, v.log.size).filterIsInstance<LogEntry.Played>().filter { it.seat == HUMAN }.map { it.card }
        val cards = if (!auctionDone && hand5 != null) hand5!! else v.hand + unshownMine
        hand = sortHand(cards, if (auctionDone) v.contract else 0)
        handCounts = List(4) { s -> if (!auctionDone) 5 else 8 - played.count { it.seat == s } }
        bubbles = bubblesFor(v, shownLog, auctionDone)
    }

    private fun bubblesFor(v: BelotView, shownLog: List<LogEntry>, auctionDone: Boolean): Map<Int, List<Bubble>> {
        val out = mutableMapOf<Int, MutableList<Bubble>>()
        if (!auctionDone) {
            // each seat's latest word in the auction
            shownLog.filterIsInstance<LogEntry.Bid>().forEach { b ->
                out[b.seat] = mutableListOf(Bubble(bidLabel(b.bid), loud = b.bid >= 7, suit = if (b.bid in 1..4) b.bid - 1 else null))
            }
        } else if (v.contract > 0) {
            out.getOrPut(v.contractSeat) { mutableListOf() } += Bubble(contractLabel(v.contract, v.doubling), loud = v.doubling > 0, suit = trumpSuitOf(v.contract))
        }
        shownLog.forEach { e ->
            when (e) {
                is LogEntry.Declared -> out.getOrPut(e.seat) { mutableListOf() } += Bubble(declarationName(e.type))
                is LogEntry.Played -> if (e.belot) out.getOrPut(e.seat) { mutableListOf() } += Bubble(declarationName(1))
                else -> {}
            }
        }
        return out
    }

    /**
     * A bot's move appears [ms] after the last move did, at the earliest, as in
     * Manille: whether the bot thought or the engine made the move for it (its
     * only card, a forced pass), the table can be followed. The thinking time
     * counts towards it.
     */
    private suspend fun paceBot(seat: Int, ms: Long) {
        val left = ms - lastShown.elapsedNow().inWholeMilliseconds
        if (left <= 0) return
        message = tr("${seatName(seat)} is thinking…", "${seatName(seat)} мисли…")
        delay(left)
    }

    private suspend fun present(v: BelotView, index: Int) {
        val e = v.log[index]
        if (e.seat == HUMAN && e !is LogEntry.Declared) confirmForced(v, index, e)
        if (e.seat != HUMAN) {
            // a card right after its seat's declaration: just long enough to read the bubble
            val afterDeclaring = e is LogEntry.Played && index > 0 && v.log[index - 1].let { it is LogEntry.Declared && it.seat == e.seat }
            paceBot(e.seat, if (afterDeclaring) DECL_SHOW_MS else BOT_MOVE_MS)
        }
        try { show(v, index, e) } finally { lastShown = TimeSource.Monotonic.markNow() }
    }

    private suspend fun show(v: BelotView, index: Int, e: LogEntry) {
        when (e) {
            is LogEntry.Bid -> {
                refreshTableUpTo(v, index + 1)
                message = if (e.seat == HUMAN) tr("You: ${bidLabel(e.bid)}.", "Вие: ${bidLabel(e.bid)}.") else "${seatName(e.seat)}: ${bidLabel(e.bid)}."
                if (e.bid >= 7 && e.seat != HUMAN) react(e.seat, "😈", "😏", tr("Double! 😈", "Контра! 😈"))
            }
            is LogEntry.Declared -> {
                refreshTableUpTo(v, index + 1)
                message = "${seatName(e.seat)}: ${declarationName(e.type)}!"
            }
            is LogEntry.Played -> {
                val before = v.log.subList(0, index).count { it is LogEntry.Played }
                val inTrick = before % 4
                if (inTrick == 0) { trickCards = emptyList(); trickSeats = emptyList() }
                trickCards = trickCards + e.card; trickSeats = trickSeats + e.seat
                refreshTableUpTo(v, index + 1)
                if (e.belot) {
                    message = "${seatName(e.seat)}: ${declarationName(1)}!"
                    if (teamOf(e.seat) == 0) cheers++
                }
                if (inTrick == 3) {
                    val trick = before / 4
                    val winner = v.winners.getOrElse(trick) { -1 }
                    lastTrickCards = trickCards; lastTrickSeats = trickSeats; lastTrickWinner = winner
                    message = if (winner == HUMAN) tr("You take the trick.", "Вие вземате ръката.")
                              else tr("${seatName(winner)} takes the trick.", "${seatName(winner)} взема ръката.")
                    reactToTrick(trickCards, trickSeats, winner, v.contract)
                    delay(TRICK_HOLD_MS - COLLECT_MS)
                    if (animations) collectTo = winner
                    delay(COLLECT_MS)
                    collectTo = -1; trickCards = emptyList(); trickSeats = emptyList()
                }
            }
        }
    }

    private fun refreshTableUpTo(v: BelotView, n: Int) { val keep = shown; shown = n; refreshTable(v); shown = keep }

    /** A resumed game: the current trick and the last finished one, straight from the record. */
    private fun restoreTable(v: BelotView) {
        val plays = v.log.filterIsInstance<LogEntry.Played>()
        val done = plays.size / 4 * 4
        val current = plays.subList(done, plays.size)
        trickCards = current.map { it.card }; trickSeats = current.map { it.seat }
        if (done >= 4) {
            val last = plays.subList(done - 4, done)
            lastTrickCards = last.map { it.card }; lastTrickSeats = last.map { it.seat }
            lastTrickWinner = v.winners.getOrElse(done / 4 - 1) { -1 }
        }
        if (v.phase == Phase.BID) hand5 = v.hand
        refreshTable(v)
    }

    // ---- the player's moves -------------------------------------------------------
    fun act(action: Int) {
        val wait = pendingHuman ?: return
        val ok = action in legal || (action >= ACTION_PLAY_NO_BELOT && (action - ACTION_PLAY_NO_BELOT) in legal)
        if (!ok) { message = tr("That is not allowed now.", "Това не е позволено сега."); return }
        wait.complete(action)
    }

    fun bid(bid: Int) = act(ACTION_BID + bid)
    fun declare(mask: Int) {
        manualDeclareOpen = false
        act(ACTION_DECLARE + mask)
    }
    fun play(card: Int) {
        val v = view ?: return
        // In MANUAL mode during Trick-1 DECLARE: tapping a card directly skips declaring!
        if (asking == Phase.DECLARE && declareMode == DeclareMode.MANUAL) {
            if (card !in v.playLegal) { message = tr("That is not allowed now.", "Това не е позволено сега."); return }
            queuedPlayCard = card
            manualDeclareOpen = false
            act(ACTION_DECLARE)  // mask 0: forgot to declare!
            return
        }
        if (card !in legal) { message = tr("That is not allowed now.", "Това не е позволено сега."); return }
        if (card in v.belotCards) {
            when (declareMode) {
                DeclareMode.AUTO -> act(card)
                DeclareMode.PROMPT -> pendingBelotCard = card
                DeclareMode.MANUAL -> act(if (belotArmed) card else ACTION_PLAY_NO_BELOT + card)
            }
            return
        }
        act(card)
    }

    fun confirmBelot(claim: Boolean) {
        val card = pendingBelotCard ?: return
        pendingBelotCard = null
        act(if (claim) card else ACTION_PLAY_NO_BELOT + card)
    }

    fun cancelBelotPrompt() { pendingBelotCard = null }
    fun dismissManualDeclare() { manualDeclareOpen = false }

    /** In-game manual declare / belot button (shown when declareMode == MANUAL). */
    fun pressManualDeclare() {
        val v = view ?: return
        if (pendingHuman == null || v.toMove != HUMAN) return
        when (asking) {
            Phase.DECLARE -> {
                manualDeclareOpen = !manualDeclareOpen
                message = if (manualDeclareOpen) tr("Choose combinations to declare.", "Изберете комбинации за обявяване.")
                          else tr("Your turn.", "Ваш ред.")
            }
            Phase.PLAY -> {
                if (v.belotCards.isNotEmpty()) {
                    belotArmed = !belotArmed
                    message = if (belotArmed) tr("Belot armed — play K or Q.", "Белот е избран — изиграйте поп или дама.")
                              else tr("Belot cancelled.", "Белотът е отменен.")
                } else {
                    message = tr("Nothing to declare now.", "Няма комбинации за обявяване.")
                }
            }
            else -> Unit
        }
    }

    /** After the score sheet: the next deal, or a new game when this one is over. */
    fun next() {
        val v = view ?: return
        if (v.phase == Phase.GAME_OVER) { start(v.match); return }
        pendingNext?.complete(Unit)
    }

    // ---- hints -------------------------------------------------------------------------
    fun toggleHint() {
        if (hints.isNotEmpty() || thinkingHint) { hints = emptyMap(); hintPick = null; return }
        val g = game ?: return
        val v = view ?: return
        if (pendingHuman == null || forced || (asking != Phase.BID && asking != Phase.PLAY) || v.toMove != HUMAN) return
        val cached = turnHint
        if (cached != null && turnHintPhase == asking) {
            showHint(cached)
            return
        }
        if (!turnHintCounted) {
            turnHintCounted = true
            stats = statsStore.countHint()
        }
        val requestPhase = asking
        val copy = g.copy()
        thinkingHint = true
        val before = message
        message = tr("Thinking about a hint…", "Мисля за подсказка…")
        val waitMark = TimeSource.Monotonic.markNow()
        turnHintWaitStart = waitMark
        scope.launch {
            val hint = withContext(worker.dispatcher) {
                worker.lock.withLock { try { copy.hint(HUMAN, maxOf(level, 1), Random.nextLong()) } finally { copy.close() } }
            }
            if (turnHintWaitStart == waitMark) {
                turnHintWaitMs += waitMark.elapsedNow().inWholeMilliseconds
                turnHintWaitStart = null
            }
            thinkingHint = false
            if (game !== g || pendingHuman == null) return@launch
            message = before
            if (hint == null || hint.values.isEmpty()) return@launch
            turnHint = hint
            turnHintPhase = requestPhase
            showHint(hint)
        }
    }

    private fun showHint(hint: Hint) {
        // a softmax at one game point: relative preference, not a probability of being right
        val top = hint.values.values.max()
        val w = hint.values.mapValues { exp((it.value - top) / TAU_POINTS) }
        val total = w.values.sum()
        hints = w.mapValues { (it.value / total * 100.0).toFloat() }
        hintPick = hint.pick.takeIf { it in hint.values }
    }

    // ---- reactions -----------------------------------------------------------------------
    private fun react(seat: Int, vararg choices: String) {
        if (!smileys || seat == HUMAN || seat !in 0..3) return
        val emoji = choices[Random.nextInt(choices.size)]
        reactions = reactions + (seat to emoji)
        later(REACTION_MS) { if (reactions[seat] == emoji) reactions = reactions - seat }
    }

    private fun later(ms: Long, block: () -> Unit) { scope.launch { delay(ms); block() } }

    private var quietTricks = 1

    /** A few words on a trick worth a remark: a big one, a capot coming, an ace or ten given away. */
    private fun reactToTrick(cards: List<Int>, seats: List<Int>, winner: Int, contract: Int) {
        if (winner < 0) return
        val points = cards.sumOf { cardPoints(it, contract) }
        val lines = mutableListOf<Pair<Int, List<String>>>()
        // a ten or an ace (or the trump jack) thrown onto the other team's trick
        cards.forEachIndexed { i, c ->
            val s = seats[i]
            if (teamOf(s) != teamOf(winner) && cardPoints(c, contract) >= 10 && i > 0)
                lines += winner to listOf("🎁", "😋", tr("Thanks for that! 🎁", "Благодаря! 🎁"))
        }
        if (points >= 30) lines += winner to listOf("🤑", "💪", tr("What a trick!", "Каква ръка!"))
        if (winner == HUMAN && points >= 20) lines += PARTNER to listOf("👏", tr("Well played! 👏", "Браво! 👏"))
        val pick = lines.firstOrNull()
        if (pick == null || (quietTricks < 1 && points < 30) || Random.nextInt(100) >= 55) { quietTricks++; return }
        quietTricks = 0
        react(pick.first, *pick.second.toTypedArray())
    }

    /** The human's smiley or line; the bots may answer. */
    fun sendReaction(text: String) {
        reactions = reactions + (HUMAN to text)
        later(REACTION_MS) { if (reactions[HUMAN] == text) reactions = reactions - HUMAN }
        if (!smileys) return
        later(900L) {
            when (text) {
                "😏", "😎", "😂" -> react(if (Random.nextBoolean()) 1 else 3, "🙄", "😒", tr("Just wait...", "Ще видим..."))
                "👍", "👏", "🎉" -> react(PARTNER, "😄", "👍", tr("Together! 🙌", "Заедно! 🙌"))
                "😩", "🙈" -> react(PARTNER, "💪", tr("We'll get them 💪", "Ще ги бием 💪"))
                else -> if (Random.nextInt(3) == 0) react(Random.nextInt(1, 4), "🙂", "😉")
            }
        }
    }

    val playerSmileys = listOf("😀", "😏", "😎", "😂", "😅", "😩", "🙈", "👍", "👏", "🎉", "🤝", "🔥")

    // ---- the end of a deal: the books ------------------------------------------------------
    private fun dealFinished(v: BelotView) {
        dealOver = true
        val r = v.result
        message = when {
            r == null -> ""
            v.contract == 0 -> tr("Everyone passed: a new deal.", "Всички пас: нова раздавка.")
            else -> tr("Deal: us ${r.points[0]}, them ${r.points[1]}.", "Раздавка: ние ${r.points[0]}, вие ${r.points[1]}.")
        }
        if (r == null || recordedDeal == v.dealNo * 2 + (if (v.match) 1 else 0)) return
        recordedDeal = v.dealNo * 2 + (if (v.match) 1 else 0)
        stats = statsStore.update { c ->
            recordDealStats(
                c, v, level,
                hangingBefore = dealHangingBefore,
                dealHintFollowed = dealHintFollowed,
                dealHintOverridden = dealHintOverridden,
                dealThinkCs = dealThinkCs,
                dealThinkCount = dealThinkCount,
            )
        }
        buildDealRecord(v, level)?.let { rec -> recentDeals = recentDealsStore.append(rec) }
        if (v.contract > 0) {
            val us = r.points[0]; val them = r.points[1]
            if (us > them) cheers++
            // reactions to the deal
            for (seat in 1..3) {
                val mine = teamOf(seat) == 0
                val won = if (mine) us > them else them > us
                when {
                    v.phase == Phase.GAME_OVER && won -> react(seat, "🏆", tr("We won! 🎉", "Победа! 🎉"))
                    r.capot && won -> react(seat, "👑", tr("Capot! 👑", "Капо! 👑"))
                    won && Random.nextInt(3) == 0 -> react(seat, "🎉", "😄")
                    !won && Random.nextInt(4) == 0 -> react(seat, "😞", "😅")
                }
            }
        }
        if (v.phase == Phase.GAME_OVER) {
            val finalUs = if (v.match) v.score[0] else r.points[0]
            val finalThem = if (v.match) v.score[1] else r.points[1]
            statsStore.recordResult(v.match, finalUs, finalThem)
            stats = statsStore.update { c ->
                recordMatchLevelStats(c, v.match, finalUs, finalThem, level, dealsInMatch = if (v.match) v.dealNo else 0)
            }
            saves.clear(); savedGame = null
        } else persist()
    }

    // ---- the saved game -----------------------------------------------------------------
    private fun persist() {
        val g = game ?: return
        val save = buildJsonObject {
            put("engine", g.save())
            put("names", JsonArray(botNames.map { JsonPrimitive(it) }))
            val v = view
            put("match", v?.match ?: true); put("us", v?.score?.get(0) ?: 0); put("them", v?.score?.get(1) ?: 0)
            put("deal", v?.dealNo ?: 1)
        }
        saves.write(save)
    }

    private fun saveSummary(): String? {
        val j = saves.read() ?: return null
        val kind = if (j.optBoolean("match")) tr("Game ${j.optInt("us")}–${j.optInt("them")}", "Игра ${j.optInt("us")}–${j.optInt("them")}")
                   else tr("Single deal", "Една раздавка")
        return tr("$kind · deal ${j.optInt("deal")}", "$kind · раздавка ${j.optInt("deal")}")
    }

    override fun close() {
        stop(); scope.cancel()
    }

    private companion object {
        const val SETTINGS = "belot_settings.json"
        /** The least time between a move on screen and a bot's next one (Manille's Pacing.botThinkMs). */
        const val BOT_MOVE_MS = 900L
        /** A bot's card after its own declaration: time to read the bubble. */
        const val DECL_SHOW_MS = 700L
        /** A finished trick rests on the table (Manille's Pacing.trickHoldMs). */
        const val TRICK_HOLD_MS = 1400L
        const val COLLECT_MS = 520L
        const val REACTION_MS = 2600L
        /** Hint softmax temperature, in game points. */
        const val TAU_POINTS = 1.0
    }
}
