# Bifrost v0.5.7 — Asymmetrische CPU+GPU-Hybrid-Schach-Engine

## Highlights & Bugfixes in v0.5.7
- **Neuer Syzygy-Standardpfad (`Y:/Syzygy`) & 6-Steiner-Integration:** `DEFAULT_SYZYGY_DIR` zeigt direkt auf `Y:/Syzygy` (mit `C:/Users/kygru/Documents/ChessBase/CompBase/Syzygy` als Fallback) und meldet `SyzygyPath` sowie `Syzygy50MoveRule` offiziell im `uci`-Handshake an.
- **Live-Elo-basierte Eröffnungswahl (Bullet vs. Blitz via `UCI_Opponent` + Lichess-Live-API):**
  - Meldet `UCI_Opponent`, `UCI_RatingAdv`, `DynamicBookByElo` (`true`), `LichessUser` (`BifrostEngine`) und `SelfElo` (`0` = Live-Abruf) per UCI an.
  - Holt sich bei `SelfElo = 0` über Windows `WinHTTP` live das aktuelle Bullet- bzw. Blitz-Rating von `lichess.org/api/user/BifrostEngine` passend zur erkannten Partie-Bedenkzeit (`60+1`/`60+2` -> Bullet, `180+1`/`180+2` -> Blitz).
  - **Gegner-Elo >= eigene Live-Elo (`SOLID`):** Filtert mit Weiß automatisch BDG (`2. e4`), Paleface (`2. f3`), `2. Sc3`-BDG/Holländisch-BDG sowie Trompowsky `4. f3` heraus (gegen `1... Sf6` exakt 50/50 `2. c4` / `2. Lg5`; gegen `1... e6` und `1... c6` solider Übergang per `2. c4`).
  - **Gegner-Elo < eigene Live-Elo (`FULL`):** Volles Repertoire inklusive aller Gambits aktiv. Bereinigte, gleichgewichtete PGN-Bücher liegen unter `Repertoire/` bereit.
- **Fix 1 — Spin-Lock-Guard & Zyklus-Deflektion:** Schliesst die `visits=4 / cyc=4`-Lücke in der PUCT-Zyklusdämpfung (aktiv ab `cyc >= 2`), lenkt eingefrorene Zyklen über `cycle_blocks` direkt auf offene Geschwister-Abweichungen um, deaktiviert den Subgraph-Reuse unmittelbar nach `tree_saturated` und fängt 0-Batch-Idle-Schleifen per Watchdog (1x Root-Reset oder sauberer `tree_saturated`-Ausstieg) ab.
- **Fix 2 — `SOLVED_WIN`-Tiebreaking & Wiederholungs-Guard (`laura-bot`-Endspiel-Fix):** Aktiviert Syzygy-WDL-Probes im CPU-Scout auch auf `ply == 0` bei unmittelbaren Schlag-/Bauernzügen (`halfmove_clock == 0`), sortiert mehrere `SOLVED_WIN`-Wurzelzüge strikt nach Matt vs. TB, 50-Züge-Reset, kürzester `mate_plies`/`mlh` und Damenumwandlung und blockiert 2-fach-/3-fach-Stellungswiederholungen in Gewinnstellungen.

## Highlights & Upgrades in v0.5.6
- **Multi-Core CPU-Scout (12-Thread-Auslastung) & Parallele Top-Kandidaten-Pruefung:** `ScoutThreads` (Standard `10`, + 1 MCTS + 1 GPU = `12 Threads`) und `ScoutDepth` (Standard `9`) sind direkt als UCI-Optionen steuerbar. Am Zugende prueft `verify_batch_tactical_cp` bis zu 4 Wurzelkandidaten gleichzeitig per Work-Stealing auf den persistenten Scout-Workern (warme `thread_local`-NNUE-Caches, bis zu 54.000 Knoten pro Kandidat).
- **Syzygy-Uebergangs-Solver (`TB_WIN_THRESHOLD = 27000`):** Erkennt erzwungene 6-auf-5-Steiner-Abwicklungen des CPU-Scouts in gewonnene Syzygy-Endspiele sofort als `BOUND_SOLVED_WIN` (`mate_plies = 400 + plies`) statt sie unmarkiert zu lassen.
- **Endspiel-Fortschritt & 50-Zuege-Dringlichkeit (Rule50-Decay):** Verstaerkt den `MLH`-Bonus auf gewonnenen Q-Plateaus (`|Q| > 0.85`, bis zu 3x Gewicht), erkennt das 50-Zuege-Remis und unzureichendes Material exakt im gesamten MCTS-Baum, daempft stille Wartezug-Ketten ab `halfmove_clock >= 40` quadratisch Richtung `0.0` und belohnt sichere Fortschrittszuege (Bauernvorstoss / Schlagzug) im gewonnenen Endspiel.

## Highlights & Bugfixes in v0.5.5
- **Fix 1 — Zyklus-Spam-Sperre & Subtree-Zykluszaehler (`subtree_cycles`):** Friert redundante Pfad-Zyklen ab dem 4. Treffer automatisch ein, solange auf dem Pfad noch echte gegnerische Abweichungen offen sind, zaehlt Subtree-Zyklen bis zur Wurzel mit, schuetzt echte rettende Dauerschachs bei Nachteil und behebt die `visit_gate`-Reihenfolge in `rank_root_edges_locked()`.
- **Fix 2 — Aktiver CPU-Scout auf Ply 2/3:** Meldet taktische Ausschlaege des Stockfish-NNUE-Scouts (`|delta_cp| >= 65` oder `|cp| >= 170` ab Tiefe 4) auch auf inneren Kanten (Ply 2 ab 6 Visits, Ply 3 ab 12 Visits) an den MCTS-Graphen zurueck und hebt unterschaetzte gegnerische Taktikzuege in PUCT und Minimax-Anchoring sofort an.
- **Fix 3 — Kalibrierte `UNC`-Schwelle (`0.61`) & Kaltbaum-Bremse fuer `smart_stop`:** Senkt die synthetische Unsicherheitsschwelle in offenen Stellungen (`|Q| < 0.75`) von `0.72` auf `0.61` und verhindert verfruehtes `smart_stop` bei kaltem Baum (`reused_nodes < 256` -> mind. 78 % Zielzeit & > 220 Visits) oder fallendem Hauptvarianten-Score.
- **Fix 4 — 3-Ply-Wurzel-Minimax-Anchoring (`anchor_root_edge_q_locked`):** Durchdringt den Q-Lag alter MCTS-Rollouts bis auf Ply 4, sobald die Verteidigungszuege auf Ply 3 abgedeckt sind.
- **Aljechin `...g6` / `...Lg7` Stil-Bias (`AlekhineG6Bias`, Standard `true`, `StyleToleranceCp = 30`) & `SoftBook`:** Bevorzugt im Aljechin automatisch den Fianchetto-Aufbau mit 30-cp-Sicherheitsnetz (inkl. Schutz fuer `2...Sd5` und `4...Sb6` gegen `4. c4`) und erweitert das Log um `scout_cp` und `cyc` fuer alle Top-Kandidaten.

## Highlights & Features in v0.5.4
- **Aljechin `...g6` / `...Lg7` Stil-Bias mit Sicherheitsnetz (`AlekhineG6Bias`, Standard `true`):** Erkennt Aljechin-Stellungen (`1. e4 Sf6 ...` sowie strukturell ueber weissen e5-Bauern) in den ersten 10 Zuegen automatisch und bevorzugt den Fianchetto-Aufbau (`...g6` gefolgt von `...Lg7`) per Wurzel-Prior-Boost und Toleranz-Tiebreaker (`StyleToleranceCp`, Standard `25 cp`). Wenn `...g6`/`...Lg7` taktisch widerlegt ist oder mehr als `25 cp` hinter dem besten Zug liegt, ueberstimmt die Suche den Stil-Bias automatisch. Unterbricht weder `2...Sd5` noch `3...d6` und greift nicht mehr, wenn bereits `...e6` gespielt wurde.
- **Soft-Book-Modus (`SoftBook`, Standard `false`):** Optionaler Modus fuer `OwnBook`, bei dem Repertoire-Zuege nicht blind in 0 ms ausgespielt werden, sondern die GPU+Scout-Suche per Prior-Boost und `StyleToleranceCp`-Sicherheitsnetz lenken.

## Highlights & Bugfixes in v0.5.3
- **Vollstaendiges UCI-Pondering (`Ponder`, `go ponder`, `ponderhit`, `bestmove ... ponder ...`):** Meldet `option name Ponder type check default false`, baut den MCTS-Graphen waehrend des Gegnerzugs ohne Zeit- oder Early-Stop-Abbruch weiter aus, setzt die Zuguhr beim Eintreffen von `ponderhit` nahtlos neu auf und liefert den erwarteten Gegenzug als `bestmove <m> ponder <p>` aus der PV. Bei `go ponder` greift kein vorzeitiger Buch-, Only-Move- oder Syzygy-Abbruch.
- **Blitz-Fix 1 (Volle DirectML-Batches & breiter Cold-Root-Primer < 350 ms):** Haelt `target_batch = 32` bis `target_ms >= 90 ms` (statt frueherer 24/16/8-Drosselung bei `< 210 ms`) und erweitert den synchronen Cold-Root-Primer bei kurzen Budgets (`< 350 ms`) auf bis zu 16 Top-Prior-Kinder, um die 175ms-Kaltwurzel-Todesspirale im Blitz zu durchbrechen.
- **Blitz-Fix 2 (Flachere Blitz-Zeitkurve):** Dynamischer Zug-Teiler in `compute_time_budget()` (`rem < 20s -> mtg = 38`, `rem < 8s -> mtg = 45`), damit im kurzen Blitz (z. B. 15s+0.2s) in den Zuegen 30-55 laenger 260-380 ms fuer stabilen Tree-Reuse uebrig bleiben.

## Highlights & Bugfixes in v0.5.2
- **Dynamisches Visit-Gate ohne 16er-Klippe:** `visit_gate` skaliert relativ mit `max_healthy_visits` (`ratio = 0.34`, bei kleinen Visit-Zahlen gedeckelt auf max. `45 %` des Spitzenreiters, `lcb_stdevs = 2.40`, Varianz-Floor `0.0081`). Eliminiert die 20 Klippenfehler aus v0.5.1 (z. B. 13 vs. 14 Visits), waehrend flache 7-vs-86-Visit-Ausreisser aus v0.5.0 weiter strikt blockiert bleiben.
- **Volle DirectML-Auslastung (Batch 32 ab 210 ms):** Entfernt die kuenstliche Batch-16-Startbremse aus v0.5.1 und hebt den Durchsatz im Blitz wieder von ~267 NPS auf >400 NPS an.
- **Cold-Root-Primer (Synchroner 8er-Startbatch):** Oeffnet bei kalter Wurzel (< 4 expandierte Kinder) zuerst synchron die Top-8-Kandidaten (~40 ms), damit das anschliessende Double-Buffering mit 32er-Batches sofort in Tiefe 3-5 geht statt auf schwache Wurzelzuege #17-#32 auszuweichen.
- **Integrierte Bifrost-Diagnose- & Regressions-Suite (`run_diagnose.bat` & `bifrost_regression`):** 36 reale Problemstellungen (`BlunderAvoid`, `WinConversion`, `Sacrifices`) mit automatischem Vorher/Nachher-Vergleich im Vertex-Tabellenformat sowie Offline-C++-Regressionspruefung.


## Bugfixes & Tuning in v0.5.1
- **Gate-Anchor-Schutz & Root-LCB-Haertung:** Verhindert, dass flache 7-17-Visit-Ausreisser den hochbesuchten Hauptzug aus dem `visit_gate` werfen (`anchor_ref_min_v >= max(24, 35%)`, `lcb_stdevs = 2.8`, `lcb_min_visits = 16`, `lcb_min_visit_ratio = 0.28`, Varianz-Floor `0.0144`).
- **Fruehes Minimax-Anchoring (`anchor_best_reply_q_locked`):** Greift ab 2 Visits statt 6 Visits und deckelt Virtual-Loss-Batch-Inflation gegen `-child.eval_q`.
- **Entschaerfter Gewinnstellungs-Zeitcut:** Kein `180ms`-Einbruch (`depth=1/2`) mehr bei `+400..+600 cp`; Drosselung erst ab `+700 cp` & `Q >= 0.992` bei niedriger Unsicherheit mit `>= 450 ms` Boden.
- **Scout-Refutation bei vergebenen Gewinnstellungen & Early-Batch-Ramping:** Erkennt Blunder von `>= +180 cp` auf `<= +15 cp` zuverlaessig als `BOUND_REFUTED` und baut in den ersten 48 Simulationen mit Batch 16 erst das Varianten-Skelett auf.


## Highlights in v0.5.0

### 1. UCI-, ChessBase- & MultiPV-Stabilitaet
- **Einheitliche MultiPV-Tiefe (`common_depth`):** Alle `multipv 1..N`-Zeilen eines Updates senden exakt dieselbe Tiefe und ein MultiPV-skaliertes `visit_gate`, sodass kurze Mattvarianten (`#1`) nicht mehr hinter laengeren Nicht-Matt-Varianten einsortiert werden und die ChessBase-Kopfzeile immer die korrekte Top-Bewertung anzeigt.
- **Sofortiger Root-Terminal-Scanner (`scan_immediate_root_terminals_locked`):** Erkennt bei Root-Expansion und Subgraph-Reuse sofort Matt in 1 (`#1`), Patt, 50-Zuege-Regel, unzureichendes Material und 3-fache Wiederholung.
- **Race-freies `stop` / Stellungswechsel (`reset_stop`):** `stop_flag_` wird atomar unter `worker_mtx` vor dem Start des Search-Jobs zurueckgesetzt und nie mehr im Search-Thread ueberschrieben. Schnelles Weiterklicken ("Wegschicken") und MultiPV-Umschalten in ChessBase koennen kein `stop`-Signal mehr verschlucken.
- **Kein 100-%-CPU-Spin & protokollkonformes `go infinite`:** Bei `arena_full` oder komplett geloestem Baum im Analyse-Modus wartet die Engine im 10-ms-Idle sauber auf `stop`, statt vorzeitig `bestmove` zu senden. Bereits bewiesene `#1`- und 1-Ply-Remis-Kanten blockieren keine alternativen MultiPV-Linien.
- **Lock-freier Scout-Abbruch & schnelles `update_config`:** `MultiPV`-Aenderungen starten den `CpuScoutPool` nicht mehr neu, und laufende Alpha-Beta-Jobs brechen bei `stop` oder Generationswechsel innerhalb von 128 Knoten (< 0,05 ms) ab.

### 2. Spielstaerke- & Pipeline-Upgrades
- **Echtes MCGS Node-Q-Sharing bei Transpositionen (`tr_q`):** `GraphNode` akkumuliert eigene Suchstatistiken (`visits`, `total_q`), die neu verknuepfte Transpositionskanten sofort uebernehmen.
- **Exakte Minimax-Matt-/Verlust-Propagation (`solver`):** Bewiesene Matt- und Verlustgrenzen propagieren inklusive exakter `mate_plies` direkt im Graphen nach oben.
- **Entkoppelte Root-Exploration:** Separate Parameter `RootFpuReduction` (`0.08`), `RootCpuctMult` (`1.18`) und `RootPolicyTemp` (`1.10`) holen starke Low-Prior-Zuege an der Wurzel deutlich frueher in die Suche.
- **Rising-Move-Scouting & dynamische Endspiel-Tiefe:** Aufsteigende ruhige Zuege auf Ply 1-3 werden ab 14 Visits automatisch vom Stockfish-NNUE-Scout nachgeprueft; ab <= 16 / 12 / 8 Steinen erhaelt der Scout +1 bis +3 Plies Zusatz-Tiefe.
- **CPU/GPU-Pre-Encoding-Overlap, Adaptives Batching & Multi-Bucket-Warmup:** Das 112-Plane-Encoding + FP16-Konvertierung (`prepare_batch`) laeuft parallel auf dem Search-Thread waehrend laufender GPU-Inferenz; DirectML wird auf den Buckets 8/16/24/32(4x)/48 vorgewaermt und `AdaptiveBatch` skaliert bei langen Budgets bzw. `go infinite` bis Batch 48.
- **Dynamischer WDL-Contempt, gehaerteter `lcb_breakthrough`, Score-Drop-Panikzeit & Remis-Zyklus-Abbruch.**

## Build (Windows / DirectML + Stockfish NNUE + Syzygy)
Einfach `build.bat` doppelklicken oder in PowerShell:
```powershell
.\setup_libs.ps1
cmake -B build -DUSE_ONNXRUNTIME=ON -DUSE_DIRECTML=ON -DUSE_SF_NNUE=ON
cmake --build build --config Release
```
