# FWI camembert — journal des optimisations

Cible (Franck, 2026-09-30) : inversion complète FEM sous **15 min** (run de référence : ~18 min,
2,39 % d'erreur en vitesse). Machine : Mac de Franck, CPU. Mesures en régime (hors compilation),
étape 0 = 3 fréquences, sauf mention.

| # | Changement | s / itération (étape 0) | Évaluations / itération | Trajectoire | Statut |
|---|---|---|---|---|---|
| 0 | Référence (run complet de Franck) | 4,3 | 4 (rafraîchissement, gradient optimiseur, essai recherche linéaire, loss après pas) | — | mesuré |
| 1 | Gradient pris dans le passage du rafraîchissement (`update_with_gradient`), loss enregistrée au début du pas | 3,5 | 2 | identique (décalée d'un pas) — test_fwi | mesuré |
| 2 | + MG reconstruit tous les 5 pas (`rebuild_every=5`) | 3,3–3,4 | 2 | identique — test_fwi (rebuild_every=2) | mesuré |
| 2b | Correctif : le projecteur persistant rend le dernier itéré (`keep_last`) — sinon chaque bloc de 5 jetait un pas | 3,4–3,9 | 2 | objectif it 15 : 0,117 (réf. 0,115, décalage d'un pas) | mesuré |
| 3 | Valeur au point courant passée au L-BFGS (`_value_at`) — la règle la réévaluait | 3,4–3,8 (inchangé) | 2 (3 appels comptés au lieu de 5) | identique au bit | mesuré — ⚠ leçon : une évaluation qui part de la solution exacte (0 it Krylov) ne coûte presque rien ; ce qui coûte, ce sont les ITÉRATIONS Krylov |
| 4 | **Recherche linéaire avec `aux`** : l'essai accepté rend (loss, gradient, état chaud) ; le pas suivant part de là sans rafraîchissement (`update_with_evaluation`, cache dans le scan) | **1,5–1,7** | **~1,2** | identique au bit (0,41644 / 0,17997 / 0,11704) ; test_fwi | mesuré — compilation 36 → 22 s |

## À faire (par potentiel)
- Réutiliser l'essai accepté de la recherche linéaire comme rafraîchissement (1 évaluation / itération au lieu de 2) : ~−40 % attendu.
- Garder l'état chaud des fréquences communes entre étapes (`with_frequencies`, codé, non mesuré sur run complet).
- Tolérance Krylov relative / plus lâche (vérifier gradient).
- Paquets de fréquences (f = 2 impose son rythme sous vmap).
- Mémoire L-BFGS entre étapes (mesurer).
- Compilation : journal (`JAX_LOG_COMPILES` + filtre `logging` lisant la pile, cf. CLAUDE.md).

| 5 | Tolérance Krylov 1e-8 → **1e-6** (absolue, ~1e-3 de ‖F₀‖) | étape 0 : −29 % sur les itérations | — | identique à 4-5 chiffres ; 1e-5 dérive (1e-3 à it 10) | mesuré |
| 6 | **Paquets de fréquences** (`packet_size=3`) : BF et HF dans des vmap séparés (f=2 : 14-21 its Krylov, f=0,5 : 9-10, tous payaient le max) | étape 2 : −15 % en régime | — | identique au bit | mesuré |
| 7 | MG tous les 3 / 5 / 10 pas | étape 2 : 62,0 / 63,7 / 64,0 s | — | — | aucun effet mesurable, gardé 5 |
| 8 | Contrôle direct + ajustement des données jittés (`predictions`) | −~8 s (302 compilations eager) | — | — | codé |

| 9 | **BUG** : `MG.relinearise` perdait `own_operator` → le CSL relinéarisé lissait l'opérateur NON décalé | its Krylov (sonde étape 2) : f=2 14-21 → 6-10, toutes fréquences 6-10 | — | — | corrigé ; en régime réel peu d'effet sur le temps (its déjà faibles), mais préconditionneur juste ; paquets devenus inutiles (retirés de l'exemple) |
| 10 | Profil XLA (Perfetto) : copies + dynamic-slices + scatter ≈ 2× les dots | — | — | — | mesuré |
| 11 | Schwarz : couleurs en boucle statique (≤ 8), plus de visite dont la correction est multipliée par 0 | bloc 5 its étape 2 : 18,6 → 17,6 s | — | identique | mesuré |
| 12 | **Lot groupé** (`grouped=True`) : UNE rétropropagation dans le réseau pour toutes les fréquences (avant : 4 copies 320×28224 = 72 Mo par éval) ; ⚠ ω donnée de GROUPE (diffusée aux sources → matrices élémentaires ×21 : 20,4 s mesuré) | bloc : 17,6 → 16,9 s ; copies 1,44 → 0,66 s | — | = vmap de lots (4e-10, tol Krylov) | mesuré |

| 13 | **MG en float32** sous FGMRES float64 (`MixedPrecision`, `RelinearisedShiftedLaplacian(precision="float32")`) ; temporaires du chemin chaud au dtype de l'entrée (produit FEM, Schwarz, cycle, LU grossier) | étape 0 : 34,7 → 27,7 s (15 its, avec compilation) | — | identique à 6 chiffres ; test solve + gradient = float64 | mesuré |

## Runs complets
- Référence (Franck) : ~18 min, 2,39 %.
- Après #1-#4 + état chaud entre étapes (run Franck, 2026-09-30) : **460 s (~7,7 min)**, 2,24 % (Felipe 2,10 %). Poussé 797dc903 (⚠ son message dit « ~4 min » : faux).
- Après #5-#8 (run Claude, 2026-09-30) : **371 s (6 min 11)**, 2,30 % ; étapes 93 / 86 / 168 s (70 / 45 / 55 its).
- Après #9-#12 (run Claude) : **346 s (5 min 46)**, 2,28 % ; étapes 91 / 61 / 170 s (75 / 40 / 60 its) — par itération −15 % (étapes 0-1), −25 % (étape 2).
- Après #13 (run Claude) : **271 s (4 min 31)**, 2,22 % ; étapes 71 / 51 / 125 s (75 / 40 / 60 its).

## 2026-09-30 — couches (3 vitesses) et faille (Marmousi simplifié)

État : API commune `scimba_jax/inverse/acoustic.py` + `Gathers`/`FWIInversion` dans `fwi.py` +
`inverse/plots.py` ; camembert réécrit dessus (objectifs it 5/10/15 identiques au run de réf.) ;
`fwi_layers.py` (MEDIUM layered|faulted, CASE). NON COMMITÉ. Aucun run complet lancé.

### Mesures (CPU, layered case00)
- Données de référence DG P3 48² (73 728 ddl) par MG CSL (Franck : 48 et MG, pas LU 45) :
  setup 58 s, puis par fréquence ~30 s de relinéarisation + 10 s (f=3, 21 it) à 40 s (f=0,5, 80 it)
  pour 21 sources ; 9 fréquences = 574 s, en cache (`fwi_layers_data/`, git-ignoré).
- Forward check FEM Q2 32² quad 10 sur le vrai milieu : 1,4e-3 → 1,1e-2 des données, bruit 13-40 %.
- `_build_preconditioners` jitté : construction d'espace 9,8 s → 0,2 s (était eager op par op).
- Étape 0 (4 f × 21) : 2,6 s / itération L-BFGS en régime ; 25,2 % → 22,9 % en 10 it.
- Par itération : ~1,3 évaluation ; 7-9 FGMRES à chaud (18-58 à froid) ; 1 FGMRES it (84 systèmes)
  = 46 ms dans chaque sens ; reconstruction MG 0,64 s (4 f) / 5 it ; relinéarisation FEM 32² 0,15 s
  par fréquence (blocs fins 0,03 s ; Jacobi 0,07 s) ; hiérarchie à 2 niveaux seulement (32 → 16).
- **Coût fixe d'une évaluation (objectif+gradient) selon la quadrature** : ordre 10 0,79 s,
  ordre 8 0,47 s, ordre 6 0,27 s ; le coût par itération Krylov ne bouge pas (91-93 ms).
- Précision correspondante (crime / plancher de bruit, vrai milieu) : q10 0,04 %, q8 0,41 %,
  q6 0,38 % — q8 n'est PAS plus précis que q6 (marge du seuil de discrépance : 2,4 %).

### Pistes, par potentiel
1. **Quadrature** (constante de Felipe = 10) : q6 → −25 % par itération environ, erreur de modèle
   0,4 % du plancher. q8 : même précision que q6, coût entre les deux → soit 6, soit 10. À trancher
   par Franck (il a proposé 8 ; la mesure dit que 8 n'apporte rien sur 6).
2. **Coût fixe restant** (0,27 s à q6) : non décomposé. Candidats : second membre (Hankel aux points
   × 84 paires), linéarisation des blocs par fréquence, pullback du réseau. Mesurer par morceaux.
3. **Hiérarchie à 2 niveaux** (32 → 16, grossier LU dense 16²) : un 3e niveau réduirait le coût
   du grossier ; vérifier le compte d'itérations (piège : trop grossier pour les hautes fréquences).
4. **Référence : 80 it à f=0,5 vs 21 à f=3** — tolérance ABSOLUE 1e-9 plus exigeante à basse
   fréquence (second membre en omega²) ; une tolérance relative diviserait probablement par 3.
5. **Relinéarisation DG P3 48² (30 s / f)** : non décomposée ; ⚠ les lignes « en bande » ont DÉJÀ été
   essayées (LineSmoother, retiré : application plus lente, construction ×1,6-2,6 seulement).
   Coût payé une fois (cache) : faible priorité.
6. Paquets de fréquences pour la référence (`packet_size`, 2-3 par vmap) si la mémoire le permet.
7. Déjà notées : FGMRES par voie (batch-aware), matvec FEM sans scatter, compilation par étape.

### Reste à faire
- Runs case00 (Felipe 2,974 %, 1-D 3,952 %) et faille régularisée (4,139 %, 1-D 5,390 %).
- Test unitaire de l'API (Gathers, FWIInversion sur petit cas, synthetic_gathers).
- Commit + push (demander).

### Suite 2026-09-30 (après la pause) — mesures, étape 0 (4 f × 21) sauf mention
- **Coût fixe d'une évaluation décomposé** (q10 / q6) : seconds membres 84 paires 0,156 / 0,053 s,
  blocs 4 f 0,084 / 0,034 s, pullback 84 paires → réseau 0,248 / 0,079 s. Hankel seul : 6 ms (pas lui).
  Seconds membres = ~30 ms partagés (réseau, PML) + **1,4 ms PAR PAIRE** (assemblage complet par paire).
- **Piste (non codée, à présenter)** : second membre LINÉAIRE en u_inc, b(f,s) = W_f · U_inc(s) ;
  les 21 sources d'une fréquence en UN produit matriciel au lieu de 21 assemblages ; idem pullback
  (u, lambda aux points de quadrature par GEMM, puis une seule contraction). Gain estimé ~0,3 s sur
  0,79 (q10), ~20 %/it. Touche le chemin d'assemblage central → expliquer avant de coder.
- **3 niveaux MG : RÉFUTÉ.** Coût/it inchangé (50,6 vs 46,2 ms : le LU dense du grossier 16² n'était
  PAS dominant, mon estimation était fausse) et f=3 diverge (500 it) — conforme au module.
- **Lisseurs** (it à froid, ms/it) : lignes 10/9 it, 46,9 ms ; faces 500 it ; Jacobi 0,5 500 it à
  basse f ; Chebyshev non relinéarisable sous trace (λmax concret). **Segments de lignes : RÉFUTÉ**
  (demi-lignes 56-59 ms/it, plus d'itérations ; quarts 165 it à f=0,5) : le coût d'un balayage est
  le NOMBRE DE COULEURS (une évaluation de résidu par couleur), pas l'application des blocs denses.
- Donc aujourd'hui : ~0,55 ms par (système × itération) FGMRES, dominé par les 2 couleurs × (pré+post)
  du Schwarz multiplicatif + matvec. Levier restant côté Krylov : moins de balayages (nu=1 déjà ?) ou
  un Schwarz ADDITIF par lignes (1 couleur, mais FGMRES tolère ; à mesurer).

### Classement des leviers au 2026-09-30
1. Quadrature 10 → 6 : −25 %/it (décision Franck ; 8 n'apporte rien sur 6).
2. Seconds membres + pullback multi-sources par GEMM : ~−20 %/it (chantier assemblage).
3. ~~Schwarz additif par lignes~~ : RÉFUTÉ — omega 0,4 : 32 ms/it (−32 %) mais 14-16 it au lieu de
   9-10, solve à froid 0,89 s vs 0,87 (bas) et 0,47 vs 0,43 (haut) ; omega 0,5 diverge. Le Krylov
   est à son point : les leviers restants sont dans le COÛT FIXE de l'évaluation (1 et 2).
4. Référence : tolérance relative (80 it à f=0,5) ; relinéarisation DG P3 30 s/f (une fois).

### 2026-09-30 soir — levier 2 FAIT (chemin par produits, FEM), non commité
- `ScatteredFEscheme` (acoustic.py) : réaction et second membre par einsum aux points de quadrature,
  raideur PML générique ; résidu = F(0) + blocs·u lu par la linéarisation ET la passe arrière.
  Cache par fréquence (`frequency_cache`, calculé une fois par étape par l'espace FWI).
  `PMLBoxDiscretisation(fast=True)` par défaut ; DG inchangé (générique).
- Piège trouvé : les colonnes des nœuds Dirichlet portent 1 - s (relèvement) ; sans ça le bloc de
  réaction différait de 45 % en PML et l'opérateur n'était plus symétrique (l'objectif, lui, était
  identique : u = 0 au bord). Corrigé par `_dirichlet_slope`, exact à 1,5e-17.
- Exactitude : résidu 4,5e-16, J v 1,8e-17 ; gradient 1,2e-12 (Krylov f32), 2,4e-15 en dense (test).
- Coût fixe d'une évaluation (q10, 4 f × 21) : 0,75 → 0,29 s (produits) → 0,24 s (+ cache).
  Évaluation convergée 1,96 → 1,39 s. **Itération L-BFGS étape 0 : 2,6 → 1,2 s**, trajectoire
  identique. Camembert : identique au chiffre près, 3,7 → 2,9 s / 5 it.
- La quadrature 10 de Felipe devient gratuite ou presque : le levier 1 (q6) n'est plus nécessaire.
- Tests : tests/test_jax/inverse/test_acoustic.py (2) ; 7 tests inverse OK.
- Coût fixe restant 0,24 s non décomposé (réseau aux 36 864 points + VJP, einsums, blocs réaction).
