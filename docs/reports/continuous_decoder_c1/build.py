from reportlab.lib.pagesizes import A4
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
                                PageBreak, KeepTogether)
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PI
T="/tmp/inter/extras/ttf/"
for n,f in [("Inter","Inter-Regular.ttf"),("Inter-B","Inter-SemiBold.ttf"),("Inter-I","Inter-Italic.ttf")]:
    pdfmetrics.registerFont(TTFont(n,T+f))
pdfmetrics.registerFontFamily("Inter",normal="Inter",bold="Inter-B",italic="Inter-I",boldItalic="Inter-B")
pdfmetrics.registerFont(TTFont("Mono","/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"))
ACC=colors.HexColor("#1f4e79"); LIGHT=colors.HexColor("#eef3f8"); GRID=colors.HexColor("#c8d1da")
body=ParagraphStyle("b",fontName="Inter",fontSize=9.3,leading=13.2,spaceAfter=5)
small=ParagraphStyle("s",parent=body,fontSize=8,leading=10.5,textColor=colors.HexColor("#444444"))
cell=ParagraphStyle("c",parent=body,fontSize=7.8,leading=9.8,spaceAfter=0)
cellb=ParagraphStyle("cb",parent=cell,fontName="Inter-B",textColor=colors.white)
h1=ParagraphStyle("h1",fontName="Inter-B",fontSize=13,leading=17,textColor=ACC,spaceBefore=10,spaceAfter=6)
h2=ParagraphStyle("h2",fontName="Inter-B",fontSize=10.5,leading=14,textColor=ACC,spaceBefore=7,spaceAfter=4)
title=ParagraphStyle("t",fontName="Inter-B",fontSize=18,leading=23,textColor=ACC,spaceAfter=4)
code=ParagraphStyle("code",fontName="Mono",fontSize=7.4,leading=9.6,backColor=LIGHT,borderPadding=4,spaceAfter=7,leftIndent=4)
W=A4[0]-36*mm
def P(t,s=body): return Paragraph(t,s)
def tab(rows,widths,hl=None):
    data=[[P(c,cellb if i==0 else cell) for c in r] for i,r in enumerate(rows)]
    t=Table(data,colWidths=[w*W for w in widths],repeatRows=1)
    st=[("BACKGROUND",(0,0),(-1,0),ACC),("GRID",(0,0),(-1,-1),0.4,GRID),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("TOPPADDING",(0,0),(-1,-1),2.5),("BOTTOMPADDING",(0,0),(-1,-1),2.5)]
    for i in range(2,len(rows),2): st.append(("BACKGROUND",(0,i),(-1,i),LIGHT))
    t.setStyle(TableStyle(st)); return t
def img(path,width=W,cap=None):
    w,h=PI.open(path).size; im=Image(path,width=width,height=width*h/w)
    return KeepTogether([im]+([P(cap,small)] if cap else []))
O="/home/user/workspace/Scimba_dev_private/examples/examples_jax/rom/outputs/"
F="/home/user/workspace/report/fig/"
s=[]
s+=[P("Continuous decoders for projection-based reduced models of parametric elliptic PDEs",title),
    P("Technical report, phase C1 of the Scimba ROM module (JAX backend). Status: implementation and first validation; material for a later publication. Prepared 2 January 2027.",small),
    P("Branch <font name='Mono'>feature/continuous-decoder</font> of Truong-Hung/Scimba_dev_private, commits c42cc9c (method, benchmarks, runs) and e235291 (model saving, best-validation checkpoints). Base 41d5eaf.",small),Spacer(1,4)]
s+=[P("1. Summary",h1),
 P("We add to Scimba a reduced model whose trial manifold is a <b>continuous decoder</b>: one neural network D(z, x) of the latent code z (dimension r) and the physical point x, read at the nodal positions of a finite-element space. The reduced solution is u(z; mu) = u<sub>lift</sub>(mu) + m · D(z, x<sub>i</sub>) (entrywise), with m the mask of free (non-Dirichlet) DOFs. The online problem is the Galerkin or LSPG projection of the full-order FE residual on the tangent of this manifold, solved by Gauss-Newton. No new online machinery was written: the decoder is a feature map of the existing nonlinear-manifold ROM, and Newton, residual assembly, tangents (automatic differentiation) and ECSW hyper-reduction are reused."),
 P("The method was validated on three benchmarks: a Poisson problem with a moving Gaussian solution (P1), an anisotropic diffusion problem with a four-dimensional parameter (P2) and a Laplace problem on an annulus with a Robin condition, whose solution manifold is a line (P3). The main findings are:"),
 P("• The construction is exact where it must be. A decoder that is linear in z reproduces linear POD-Galerkin/LSPG to 1e-15, the ECSW quadrature on all entities equals the full decode to 3e-17, the Dirichlet DOFs are exactly zero and no recompilation occurs for new parameters or weights."),
 P("• On P1 the decoder with r = 2 (the parameter dimension) reaches a mean test error of 1.08e-2. This is 13 times lower than POD-Galerkin at the same r (1.42e-1) and comparable to POD with r = 5 (1.19e-2), but just above the 1e-2 target."),
 P("• On P3 the decoder with r = 1 reaches 2.06e-2, missing the 1e-4 target and worse than POD with r = 1 (1.16e-2). The linear ROM with r = 2 is exact (1.6e-14)."),
 P("• On P2 the decoder with r = 4 has a median error of 1.11e-1, similar to POD-Galerkin at r = 4 (1.23e-1) and well above POD at r = 16 (3.2e-2); 5 of 50 solves fail (2 NaN), including one out-of-range test parameter."),
 P("• In every case the reduced error tracks the decoder's training reconstruction error. The limiting factor is the quality of the learned manifold, not the Gauss-Newton solve. Galerkin is consistently better than LSPG in the default L2-dual metric."),
 P("• Without hyper-reduction the online cost is O(N) per iteration and the ROM is not faster than the FOM at these sizes. ECSW works on the closure of the decoder but its current implementation only fits in memory for N ≤ 300."),
 P("• Trained models are saved as plain arrays (npz, optional torch .pth) with a JSON specification. They reload in a fresh process and give bit-identical decodes and solves, with no training data required.")]
s+=[P("Results against the targets",h2),
 tab([["Benchmark","Target","Measured (held-out test set)","Status"],
      ["P3 linear ROM, POD r = 2","< 1e-10","1.6e-14","met"],
      ["P3 decoder r = 1, Galerkin","< 1e-4","2.06e-2 (POD r = 1: 1.16e-2)","missed"],
      ["P1 decoder r = 2, Galerkin, mean","< 1e-2 and < POD r = 2","1.084e-2 (max 2.04e-2); POD r = 2: 1.42e-1","missed narrowly; 13x better than POD"],
      ["P2 decoder r = 4, Galerkin","no target; compare POD r = 4, 16","median 1.11e-1; POD 1.23e-1 / 3.2e-2","reported"]],
     [.27,.2,.33,.2])]
s+=[P("2. Method",h1),
 P("<b>Decoder.</b> D: R<super>r+e</super> → R is a multilayer perceptron applied to [z; φ(x)], where φ is the identity or a Fourier embedding [x; sin 2πBx; cos 2πBx] with a fixed Gaussian matrix B (available, not used in the runs below). The runs use 4 hidden layers of width 64 with tanh. On a nodal Lagrange space the map z → (D(z, x<sub>i</sub>))<sub>i</sub> is a feature map with no stored modes. The node positions are static data and the weights are the only trainable leaves, each held once in the model pytree."),
 P("<b>Local evaluation.</b> The map provides D(z, x<sub>i</sub>) on any subset of DOFs at a cost proportional to the subset size. This is what a hyper-reduced residual needs: the sampled elements only require the decoder at their own nodes, so the online cost does not depend on N."),
 P("<b>Projection.</b> With J(z) = ∂u/∂z (automatic differentiation), Galerkin solves J<super>T</super> R(u(z); mu) = 0 and LSPG minimises ||R(u(z); mu)|| in the dual of the L2 mass metric. Both are solved by Gauss-Newton, at most 30 iterations, residual tolerance 1e-12 after scaling by the median training residual, starting from the mean training code."),
 P("<b>Training (offline).</b> The decoder is trained as an autoencoder with an MLP encoder E: R<super>N</super> → R<super>r</super> (one hidden layer of 64) on the homogeneous snapshots u − u<sub>lift</sub>. The loss is the relative squared reconstruction error on random minibatches of 32 snapshots and 1024 DOFs. The optimiser is Adam with cosine learning-rate decay from 2e-3 to 2e-5, run for 20000 steps in float64. The encoder serves only to provide the mean start code and is dropped from the deployed model. A separate validation set (Latin hypercube, seed 2) chooses the best checkpoint; it is never trained on."),
 P("<b>Hyper-reduction.</b> ECSW (non-negative empirical quadrature) is fitted on the closure of the sampled elements, i.e. the DOFs their residual depends on. It applies to Galerkin only; the existing empirical quadrature refuses LSPG."),
 P("<b>Model files.</b> Each run folder holds checkpoints/best and checkpoints/last. Each checkpoint contains decoder.npz and encoder.npz with keys such as layers.0.weight, plus the static arrays (free-DOF mask, Fourier matrix, mean code, optional auto-decoder latents). A spec.json records the layer widths and activations, r, the shape and SHA-256 hash of the DOF coordinates, the problem name and mesh arguments, the training configuration and history, the git commit and the seed. Torch .pth copies are written when torch is importable. Nothing is pickled. Loading checks the mesh hash and r and raises a clear error on a mismatch.")]
s+=[P("3. Benchmarks",h1),
 tab([["","PDE and boundary conditions","Parameters","Discretisation","Samples (train / val / test)"],
  ["P1","−Δu = f on (−π/2, π/2)<super>2</super>, u = 0 on the boundary; exact u = exp(−|x−mu|<super>2</super>/2) sin 2x sin 2y","mu in [−0.5, 0.5]<super>2</super>","Q1, 65 x 65 nodes, N = 4225","400 / 40 / 50 (LHS)"],
  ["P2","−div(D(x; eps) grad u) = f, u = 0 on ∂(0, 1)<super>2</super>; D = [[eps x<super>2</super>+y<super>2</super>, (eps−1)xy], [(eps−1)xy, x<super>2</super>+eps y<super>2</super>]], f Gaussian at (mu1, mu2) of width 0.025 sigma<super>2</super>","(mu1, mu2, eps, sigma) in [0.4, 0.6]<super>2</super> x [0.01, 1] x [0.1, 0.8]","Q1, 65 x 65 nodes, N = 4225","400 / 40 / 3 fixed + 47 (LHS)"],
  ["P3","−Δu = 0 on 0.25 < |x| < 1; Dirichlet u = 1 − ln mu / ln 4 outside, Robin ∂u/∂n + u = 2 + (4 − ln mu)/ln 4 inside; exact u = 1 − ln(mu|x|)/ln 4","mu in [2.4, 2.6]","Q1 quadrilaterals, 16 x 128 cells, N = 2176","100 / 20 / 20 (LHS)"]],
  [.05,.38,.2,.19,.18]),
 Spacer(1,4),
 P("FOM accuracy against the exact solutions: P1 8.5e-4, P3 3.1e-4 (3.4e-3, 7.9e-4 and 1.9e-4 under successive mesh refinements). The P2 fixed test points are mu<sub>a</sub> = (0.51, 0.54, 0.52, 0.55), mu<sub>b</sub> = (0.48, 0.53, 0.41, 0.89) and mu<sub>c</sub> = (0.46, 0.52, 0.05, 0.12). mu<sub>b</sub> lies outside the training box (sigma = 0.89 > 0.8) and mu<sub>c</sub> is strongly anisotropic with a narrow source.",small)]
s+=[P("4. Verification",h1),
 P("Unit tests T1–T12 (tests/test_jax/rom/test_continuous_decoder.py) and S1–S4 (test_continuous_io.py) run on small meshes. The measured values are:"),
 tab([["Test","What is checked","Measured"],
  ["T1","decoder on a DOF subset = rows of the full decode; no N-sized intermediate","bitwise; largest intermediate 16"],
  ["T2","tangent vs central differences","5.1e-12"],
  ["T3","decoder linear in z = linear POD ROM (Galerkin / LSPG)","7.6e-16 / 1.4e-15"],
  ["T4","first-order optimality at z* (Galerkin / LSPG)","8.7e-13 / 0"],
  ["T5","ECSW on all entities = full decode (decoded fields)","2.8e-17 (field gap 3.1e-16)"],
  ["T6","no recompilation for new mu, weights or ECSW weights","0 recompilations"],
  ["T7","du/dmu vs finite differences","2.6e-9"],
  ["T8","Dirichlet DOFs of the decoded field","exactly 0"],
  ["T9","P3 snapshots lie on a line (POD r = 2; centred r = 1)","2.0e-15 / 2.1e-16"],
  ["T10 / T11","P1 source = −Δ(exact); P2 diffusion tensor SPD","8.9e-16; min eigenvalue 4.0e-5"],
  ["T12","training deterministic for a fixed seed","bitwise"],
  ["S1","save/load: decode at random z; Galerkin / LSPG z*","0; 5.1e-16 / 1.8e-15"],
  ["S2","torch .pth gives the npz result","bitwise"],
  ["S3","wrong mesh, wrong r, edited spec","all raise"],
  ["S4","load in a fresh Python process","gap ≤ 1e-12"]],[.1,.58,.32])]
s+=[P("5. Results",h1),
 img(F+"error_vs_r.png",cap="Figure 1. Mean relative L2 error against the FOM on the held-out test set, POD-Galerkin and POD-LSPG for increasing r, and the continuous decoder at its latent dimension. For P2 the decoder markers show the median, because two solves return NaN and one diverges. Dotted lines mark the targets (P1 1e-2, P3 1e-4)."),
 Spacer(1,4),
 tab([["","P1 (r = 2)","P2 (r = 4)","P3 (r = 1)"],
  ["Decoder Galerkin, mean / max","1.084e-2 / 2.04e-2","median 1.11e-1; max 26.8; 2 NaN","2.06e-2 / 4.14e-2"],
  ["converged (≤ 30 iterations)","50 / 50 (3–6 iter.)","45 / 50","20 / 20 (3–4 iter.)"],
  ["Decoder LSPG, mean","8.90e-2 (48 / 50 conv.)","median 6.39e-1 (22 / 50)","2.08e-2 (14 / 20)"],
  ["Training reconstruction (validation)","1.12e-2 (1.16e-2)","1.68e-1 (1.66e-1)","1.80e-2 (1.81e-2)"],
  ["POD-Galerkin, same r","1.42e-1","1.23e-1","1.16e-2"],
  ["POD-Galerkin, r = 16 (P3: r = 2)","1.40e-5","3.22e-2","1.6e-14"],
  ["Decoder vs exact solution","1.09e-2","—","2.06e-2"],
  ["Training time (20000 steps)","1310 s","1388 s","1191 s"],
  ["Online time per solve, Galerkin / LSPG","410 / 893 ms","2742 / 1771 ms","42 / 421 ms"],
  ["FOM time, all snapshots and tests","22 s (450 solves)","270 s (490 solves)","21 s (140 solves)"]],[.34,.22,.24,.2]),
 Spacer(1,5),
 P("P2 fixed test points, decoder Galerkin: mu<sub>a</sub> 5.3e-2, mu<sub>b</sub> 1.46e-1 (extrapolation), mu<sub>c</sub> 1.12. LSPG: 4.3e-1, 7.5e-1, 3.4. A smaller P1 run (33 x 33 nodes, 100 training parameters, 5000 steps) gives 4.02e-2 for Galerkin and 1.81e-1 for LSPG.",small),
 img(F+"training.png",cap="Figure 2. Training history: mean relative reconstruction error on the training and validation snapshots (recorded every 250 steps) and the minibatch loss (relative squared error). The validation curve follows the training curve, so there is no sign of overfitting, and it is still decreasing at the last step; the best checkpoint is therefore the last one in all three runs. P3 plateaus at about 1.8e-2 after 5000 steps."),
 img(F+"error_spread.png",width=.75*W,cap="Figure 3. Spread of the per-parameter test errors of the decoder ROM (G: Galerkin, LSPG). The P2 failures are concentrated in the strongly anisotropic, narrow-source corner of the parameter box.")]
s+=[P("Fields",h2),
 img(O+"continuous_decoder_poisson.png",cap="Figure 4. P1: POD and decoder errors as a function of r (left), FOM at the worst test parameter (centre), decoder Galerkin minus FOM at that parameter (right)."),
 img(O+"continuous_decoder_anisotropic.png",cap="Figure 5. P2, same layout. The worst finite case is in the highly anisotropic corner of the parameter box."),
 img(O+"continuous_decoder_annulus.png",cap="Figure 6. P3, same layout. The hole is masked in the plots.")]
s+=[P("6. Discussion",h1),
 P("<b>Where the error comes from.</b> In all three problems the Galerkin error of the reduced solution is within a few percent of the decoder's reconstruction error on the training snapshots (1.08e-2 vs 1.12e-2 on P1, 2.06e-2 vs 1.80e-2 on P3). Gauss-Newton converges in 3–6 iterations where the manifold is good. Improving accuracy therefore means improving the fit of the manifold (capacity, training length, loss, embedding), not the online solver."),
 P("<b>P3 is hard for this decoder, not for the ROM.</b> The exact solution manifold is affine in mu, so the linear ROM with r = 2 is exact. The continuous decoder with r = 1 must encode the same line through a tanh MLP in (z, x) and plateaus at about 2e-2. The logarithmic profile near the inner circle is not captured to 1e-4 by this architecture and loss within 20000 steps. This is a useful negative result: a nonlinear decoder does not automatically recover a low-dimensional affine structure. Centring (u − mean, r = 1 exact, test T9) or a linear skip path in z are the obvious remedies."),
 P("<b>P1 shows the intended gain.</b> With r equal to the parameter dimension, the decoder beats POD at the same r by an order of magnitude and matches POD with r = 5. This is the classical argument for nonlinear manifolds on transport-like problems (here a moving Gaussian)."),
 P("<b>P2 is the limit of the present setup.</b> With eps down to 0.01 and narrow sources, the solution set is much richer. At r = 4 the decoder is only slightly better than POD at r = 4 in median, and it is not robust in the anisotropic corner. A larger r, longer training, residual-based (physics) terms in the loss or a parameter-aware latent would be needed."),
 P("<b>LSPG.</b> In the default metric (the dual of the L2 mass, i.e. a discrete H<super>−1</super>-like norm of the residual), LSPG is markedly worse than Galerkin on these elliptic problems and converges less reliably. The energy metric available in the code base (residual_metric) was not tried; for symmetric coercive problems it should bring LSPG close to Galerkin."),
 P("<b>Cost.</b> Without hyper-reduction each Gauss-Newton iteration decodes all N nodes and assembles the full residual, so the ROM is slower than the batched FOM here. The sampled-decode path exists and is exact (T1, T5). However, the current ECSW closure fit builds dense closure maps whose memory grows quadratically with the sampled set. It ran at N = 289, where it gives the same error as the full decode (5.076e-1 for a 200-step decoder) at 128 ms vs 7.7 ms online. At N = 1089 it ran out of 7.9 GB, and at N = 4225 it had not finished after 25 min. An entity-local sparse refit is required before speed-ups can be reported.")]
s+=[P("7. Limitations and open work",h1),
 P("• No hyper-reduced results at the benchmark sizes (see above); no speed-up claims can be made yet. Hyper-reduced LSPG (residual DEIM) was not run."),
 P("• No Sobolev term (∂D/∂x matching) and no residual collocation at arbitrary points, the natural next step for a continuous decoder."),
 P("• Single seed and single architecture per problem; the error bars in a publication would need several seeds. Large trainings are not bit-for-bit reproducible across processes: rerunning P1 moved the mean from 1.07e-2 to 1.084e-2. The determinism test only covers a small case."),
 P("• The offline build computes training states even when no hyper-reduction is used, which limits the number of training parameters at N = 4225 on 8 GB. The example driver works around it by building on the first 40 parameters."),
 P("• Three pre-existing failures in test_time_rom.py (also failing on the base commit) and an abort late in a single-process run of the full ROM suite, in test_training_l.py, which passes on its own. Neither involves the new code."),
 P("• The saved checkpoints record commit c42cc9c, the commit before the saving code was committed."),
 P("<b>Suggested experiments for publication:</b> (i) the decoder with a linear skip path or centring on P3, aiming at 1e-4; (ii) a sweep of r (1–6) and width on P1 and P2 with 3–5 seeds; (iii) LSPG in the energy metric; (iv) a sparse ECSW refit and online timings at N = 4225 and above; (v) comparison with a discrete (DOF-wise) convolutional or dense autoencoder decoder at equal r, to isolate the benefit of the continuous representation; (vi) mesh transfer: evaluate a trained D on a refined mesh, which the continuous form allows and a discrete decoder does not.")]
s+=[P("8. Reproducibility",h1),
 P("Environment: Python 3.11 (uv), JAX 0.10.2 on CPU, float64, torch 2.10 for the .pth files; cloud sandbox with 2 x86_64 cores and 7.9 GB RAM. The Intel macOS machine could not install jaxlib ≥ 0.10."),
 P("uv sync --python 3.11<br/>.venv/bin/python -m pytest -n 0 tests/test_jax/rom/test_continuous_decoder.py \\<br/>&nbsp;&nbsp;tests/test_jax/rom/test_continuous_io.py tests/test_jax/rom/test_public_api.py<br/>cd examples/examples_jax/rom<br/>../../../.venv/bin/python continuous_decoder_poisson.py&nbsp;&nbsp;&nbsp;# --small, --quick<br/>../../../.venv/bin/python continuous_decoder_anisotropic.py<br/>../../../.venv/bin/python continuous_decoder_annulus.py<br/>cd ../../..<br/>.venv/bin/python experiments/continuous_decoder/load_and_solve.py \\<br/>&nbsp;&nbsp;examples/examples_jax/rom/outputs/continuous_decoder_poisson --mu 0.1 -0.2",code),
 P("A rerun of an example reloads its saved checkpoint instead of retraining; delete outputs/&lt;run&gt;/checkpoints to retrain. load_and_solve on the P1 checkpoint at mu = (0.1, −0.2) gives 9.5e-3 against the FOM in 4 Galerkin iterations."),
 P("Materials in the repository",h2),
 tab([["Item","Path"],
  ["Method","src/scimba_jax/rom/manifold/continuous.py, continuous_training.py, continuous_io.py"],
  ["Benchmarks","src/scimba_jax/rom/manifold/continuous_problems.py"],
  ["Tests","tests/test_jax/rom/test_continuous_decoder.py, test_continuous_io.py"],
  ["Example driver and scripts","examples/examples_jax/rom/continuous_decoder_{common,poisson,anisotropic,annulus}.py"],
  ["Results (JSON, PNG)","examples/examples_jax/rom/outputs/continuous_decoder_*.{json,png}"],
  ["Trained models","examples/examples_jax/rom/outputs/&lt;run&gt;/checkpoints/{best,last}/ (npz, pth, spec.json)"],
  ["Design notes and traps","src/scimba_jax/rom/notes/continuous_decoder_c1.md"],
  ["Run logs",".agents/user_guide/methods/logs/rom.md; models/poisson/log.md; models/anisotropic_diffusion/log.md"]],[.27,.73])]
def deco(c,d):
    c.saveState(); c.setFont("Inter",7.5); c.setFillColor(colors.HexColor("#777777"))
    c.drawString(18*mm,10*mm,"Continuous decoder ROM, phase C1, technical report"); c.drawRightString(A4[0]-18*mm,10*mm,str(d.page)); c.restoreState()
doc=SimpleDocTemplate("/home/user/workspace/report/continuous_decoder_c1_report.pdf",pagesize=A4,leftMargin=18*mm,rightMargin=18*mm,
    topMargin=16*mm,bottomMargin=16*mm,title="Continuous decoders for projection-based ROMs of parametric elliptic PDEs (phase C1)",author="Perplexity Computer")
doc.build(s,onFirstPage=deco,onLaterPages=deco)
