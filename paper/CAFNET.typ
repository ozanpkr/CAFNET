#set document(title: "Contrastive Attention Fusion for Micro-Doppler Signature Classification", author: ("Ozan Peker", "Fırat Hardalaç", "Özkan Altay"))
#let ink = rgb("#183955")
#let teal = rgb("#006a69")
#set page(paper: "a4", margin: (x: 21mm,y: 21mm),
 header: text(size: 8pt,fill: teal,weight: "bold")[CAFNET  /  RADAR SIGNAL CLASSIFICATION #h(1fr) REVISED MANUSCRIPT],
 footer: context text(size: 8pt,fill: ink)[Peker, Hardalaç & Altay #h(1fr) #counter(page).display("1 / 1",both:true)])
#set text(font:"Libertinus Serif",size:11pt,fill:rgb("#162532"))
#set par(justify:true,leading:0.64em)
#set heading(numbering:"1.1")
#show heading: set text(fill:ink)
#show heading.where(level:2): set text(size:12pt,fill:teal)
#let caption(body) = block(width:100%,above:9pt,below:5pt,text(size:9.5pt,weight:"bold",fill:ink,body))
#let tab(n,..cells) = block(width:100%,{
 set text(size:9.3pt)
 table(columns:(1fr,) + (auto,) * (n - 1),align:(x,y)=>if x==0 {left} else {right},stroke:none,
 fill:(x,y)=>if y==0 {ink} else if calc.odd(y) {rgb("#eef4f6")} else {white},
 inset:(x:5pt,y:4pt),..cells.pos().enumerate().map(((i,c))=>if i < n {text(fill:white,weight:"bold",c)} else {c}))
})
#text(23pt,weight:"bold",fill:ink)[Contrastive Attention Fusion for Micro-Doppler Signature Classification]
#v(5pt)
*Ozan Peker¹²³\*, Fırat Hardalaç² and Özkan Altay³* \
#text(9.5pt)[¹ Graduate School of Natural and Applied Sciences, Gazi University, Ankara, Türkiye \
² Department of Electrical and Electronics Engineering, Gazi University, Ankara, Türkiye \
³ Turkish Aerospace Industries, Ankara, Türkiye  ·  \* ozan.peker\@gazi.edu.tr]
#block(fill:rgb("#edf5f4"),width:100%,inset:11pt)[
*Abstract* \
A radar spectrogram classifier can use fewer parameters by stopping its backbone early. Whether the shorter network retains discriminative features is a separate question. We study Contrastive Attention Fusion Net (CAFNET), which adds two squeeze-and-excitation gates to truncated ResNet18 and MobileNetV3-Small backbones and supervises two depths with a shared contrastive objective. The original six-class DIAT-μSAT experiment reported test accuracies of 99.79% and 98.97%, respectively. The corresponding full backbones achieved 99.38% and 98.35%. The original split and run-level predictions are unavailable for paired analysis. A one-epoch replication check predicted only one class. In a separate architecture audit, removing the projection heads at inference yields 75.00% and 87.46% fewer parameters than the full classifiers. On one Apple M4 CPU thread, mean forward latency decreased from 14.45 to 12.35 ms and from 10.45 to 7.07 ms, respectively. Truncation accounts for the parameter savings. The independent accuracy contributions of attention and contrastive supervision remain uncertain.
]
#text(9.5pt)[*Keywords*  micro-Doppler · radar spectrograms · channel attention · supervised contrastive learning]
= Introduction
Rotor motion modulates radar returns and produces time-varying spectral structure. Classifying a supplied spectrogram is one step in a monitoring pipeline. It assumes the observation interval has already been selected and a time–frequency image has been formed. An image classifier alone cannot establish the probability of detecting an approaching aircraft or the false-alarm rate in an empty scene.

This study asks two questions. How much computation can be removed by classifying from an intermediate feature map? At a fixed truncation point, does adding channel attention and supervision at two depths improve discrimination? The first question is answerable from the architecture. The second requires matched training comparisons. The distinction matters because the original experiment changed depth and attention together.

We describe prior approaches in Section 2, define the model in Section 3, and separate the historical classification experiment from the revised evaluation protocol in Section 4. Sections 5 and 6 examine accuracy, model cost and hardware-dependent latency, then discuss the limits of the evidence.
#pagebreak()
= Related work
*Input representation and compact networks.* DIAT-μSAT provides rendered radar signatures \[1\]. Image resolution, plot boundaries and partition choices can influence what a model learns \[2\]. Methods that improve the time–frequency representation before classification answer a different question from methods that operate on fixed images. Park and Park \[3\] combine image generation with a 4.88 K-parameter CNN. Their reported mean accuracy of 99.21% concerns their own evaluation. On DIAT-μSAT, Kumawat et al. \[4\] report 97.3% with DIAT-RadSATNet (approximately 0.45 M parameters). Neither comparison controls for the split, preprocessing and training budget used here. The smaller network in \[3\] also rules out a general claim of minimum model size.

*Channel weighting.* Squeeze-and-excitation (SE) \[5\] uses global spatial summaries to adjust channel amplitudes. A channel may respond to a rotor harmonic, but it may also encode a plot margin. Global averaging gives no guarantee that the gate suppresses clutter. Efficient channel attention (ECA) \[6\] offers a compact control by mixing neighboring channel descriptors without a bottleneck. MobileNetV3-Small already includes internal SE modules. Prior UAVDetect work compared SE, ECA and gated channel transformation on three radar image datasets \[8\]. Our comparison concerns only the additional gates at stage boundaries.

*Supervision at different depths.* Supervised contrastive learning \[7\] brings same-label representations together relative to other samples. We use two depths of the same image in place of stochastic views. This can encourage class consistency across depths, although it may also suppress useful differences between early and late features. The relevant comparison is therefore with the identical compact network trained using cross-entropy alone.
= Architecture and objective
== Truncation and attention
Let $x_2$ and $x_3$ denote the outputs after the first and second added gates. The deeper stage consumes $x_2$. Both networks use randomly initialized torchvision backbones. The full controls retain their original feature stacks and use six output logits.
#caption[Table 1. Retained stages and feature dimensions at 224 × 224 input. Slice ends are exclusive.]
#tab(4,[Backbone],[Through first gate],[Through second gate],[Omitted],
[ResNet18],[stem, layers 1–2],[layer 3],[layer 4],
[Channels × spatial],[128 × 28 × 28],[256 × 14 × 14],[original head],
[MobileNetV3-Small],[features 0–3],[features 4–8],[features 9 onward],
[Channels × spatial],[24 × 28 × 28],[48 × 14 × 14],[original head])
For a retained map $U$ with $C$ channels, let $g$ denote global average pooling. Each added gate returns
$ U ⊙ sigma(W_2 "ReLU"(W_1 g(U))) , $
where the product broadcasts channel weights over spatial positions. The two bias-free pointwise convolutions reduce the width to $floor(C/16)$ and restore it to $C$. The hidden widths are 8 and 16 for ResNet18, and 1 and 3 for MobileNetV3-Small. The compact classifier uses a single affine map from $g(x_3)$ to six logits.
#pagebreak()
== Cross-depth supervised contrastive loss
#block(fill:rgb("#edf5f4"),width:100%,inset:10pt)[
#align(center)[*Image* → retained early layers → SE → $x_2$ → retained late layers → SE → $x_3$ → pool → logits \
$x_2$ → pool → projection → $z_2$ #h(14pt) $x_3$ → pool → projection → $z_3$ \
#text(fill:teal)[Training only: both normalized embeddings enter one contrastive loss.]]
]
#text(size:9.5pt)[*Figure 1.* The forward path uses the retained stages in Table 1. Only the two projection branches are removed for inference.]

As shown in Figure 1, each image supplies two embeddings. For depth $d in {2,3}$, we project $g(x_d)$ with an independent affine layer to 64 coordinates and normalize the result to unit Euclidean norm. A common dimension allows dot products across unequal channel widths. The single linear projection limits training overhead. Its superiority to deeper projections has not been tested.

For a batch of $B$ images, stack the two sets of embeddings into $z_1, dots, z_(2B)$ with repeated labels $y_i$. Here the subscript indexes rows of the stack. Define $I={1, dots, 2B}$, $A(i)=I without {i}$ and $P(i)={p in A(i) : y_p=y_i}$. Each anchor has at least its paired depth as a positive. Other same-class examples contribute both depths, including same-depth pairs. With temperature $tau=0.07$, the objective follows \[7\]:
$ L_"con" = - 1/(2B) sum_(i in I) 1/(|P(i)|) sum_(p in P(i))
 log (exp(z_i^T z_p / tau))/(sum_(a in A(i)) exp(z_i^T z_a / tau)) . $
$ L = L_"CE" + alpha L_"con" . $
The original implementation used $alpha=sigma(s)$ with a scalar $s$ initialized to zero. Thus $alpha$ started at 0.5 and remained bounded. Since $(partial L)/(partial s) = alpha(1-alpha)L_"con" >= 0$, the loss itself favors smaller weights. No explicit lower bound away from zero was imposed. The scalar was outside the saved model state, so the historical terminal value cannot be recovered from those weights.

The revised protocol fixes $alpha=0.5$ to match the original starting value and remove the incentive to decrease it. This is a reproducible reference choice. Validation should compare weights 0.1, 0.5 and 1.0 and temperatures 0.05, 0.07 and 0.2 before a confirmatory test. The original accuracies do not evaluate this change.
== Gradient paths
For parameters upstream of $x_2$, the gradient contains the classifier path through $x_3$, a contrastive path through the late projection, and a direct term through the early projection. The latter bypasses the later stage. It supplies auxiliary supervision to earlier layers. Residual connections already provide short paths within the backbones. Writing $J_(b,a)=(partial b) / (partial a)$ for the Jacobian of $b$ with respect to $a$, the gradient for early parameters $theta$ takes the form
$ nabla_theta L = J_(x_2,theta)^T [J_(x_3,x_2)^T (nabla_(x_3) L_"CE" + alpha J_(z_3,x_3)^T nabla_(z_3) L_"con") + alpha J_(z_2,x_2)^T nabla_(z_2) L_"con"] . $
Here $z_2$ and $z_3$ denote the two depth-specific embedding batches in Figure 1. The final term acts directly on the earlier representation. Its direction may reinforce or oppose the gradient through the later stage. The existence of this term establishes neither a larger gradient norm nor a reduction in vanishing gradients.
#pagebreak()
= Experimental design
== Data and partitioning
DIAT-μSAT contains 4,849 spectrograms acquired with a 10 GHz continuous-wave radar \[1\]. The six labels are two-blade rotor, three short blades, three long blades, quadcopter, bionic bird, and a two-blade rotor together with a bionic bird. The combined scene is a single class. A bionic bird is a mechanical target. The experiment does not measure discrimination from live birds.

The original loader requested an 80/10/10 train/validation/test split within class folders with seed 1337 when no split directory existed. It reused existing directories otherwise. It did not group by recording. Without the actual file listing, neither exact counts nor separation of adjacent segments can be established. The nominal proportions cannot determine a test denominator.

For replication, assign entire acquisition sessions to partitions while keeping class proportions as close as feasible to 80/10/10. Freeze the assignment before fitting. The revised loader records file paths, labels, group IDs and content hashes. It rejects group overlap and byte-identical files across splits. A folder-only fallback checks exact duplicates but cannot establish recording independence. Near-duplicates and rendering artifacts require additional checks \[2\].
== Archive audit and filename blocks
The downloaded release contains ten ZIP parts. After combining parts by class we found 4,849 JPEG files. SHA-256 identified two byte-identical pairs within classes, images 782 and 783 of the three-long-blade rotor and images 798 and 799 of the bionic bird. We retained the lower index in each pair. The long-blade sequence also omits index 354. Table 2 lists the resulting assignment. These counts apply only to this replication.
#caption[Table 2. Archive audit and replication split. Raw includes duplicates. The three partition columns count unique files.]
#tab(6,[Target],[Original pixels],[Raw],[Train],[Validation],[Test],
[Bionic bird],[700 × 525],[800],[639],[80],[80],
[Combined scene],[1400 × 1050],[815],[655],[80],[80],
[Quadcopter],[1400 × 1050],[835],[680],[80],[75],
[Three long blades],[1400 × 1050],[799],[639],[79],[80],
[Three short blades],[1400 × 1050],[800],[640],[80],[80],
[Two blades],[1400 × 1050],[800],[640],[80],[80],
[*Total*],[—],[*4,849*],[*3,893*],[*479*],[*475*])
All 800 bionic-bird images have half the pixel width and height of every other target. Source resolution alone identifies membership in this class before resizing. Although the network receives a fixed spatial size, interpolation may leave class-dependent texture. This finding motivates a control that first downsamples every image to the common lower resolution and a second analysis excluding that class. It does not show that the network used this cue.

The supplied filenames carry a class and a numeric index without a verified recording identifier. Within each class we form consecutive blocks of 40 indices starting at 1, shuffle blocks using Python’s random generator seeded once with 1337, and reserve two blocks each for validation and test. The remainder form the training set. This keeps nearby indices together within each block while preserving roughly the original proportions. Adjacent blocks can still share a recording. The assignment is a sensitivity analysis, and no claim of session independence follows.
#pagebreak()
== Controlled comparisons
For each backbone, compare the full classifier with four compact variants at the same cut. These are the unmodified cut with cross-entropy, the cut with extra SE, the cut with contrastive supervision only, and CAFNET with both. Compare the full and plain cut for truncation, then compare SE and CAFNET for the conditional contrastive effect. Repeat with and without the extra gates to assess interaction. ECA with a three-tap channel convolution, ShuffleNetV2 ×1.0 and EfficientNet-B0 provide additional controls. Only architectural measurements are available for the new controls.

Use independent seeds 11, 22, 33, 44 and 55 with matched sample orders across variants. Each run uses RGB inputs resized to 224 × 224 and fixed ImageNet channel means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). These preserve the original input scale across runs. They do not imply pretrained weights or a distributional match to radar images. No stochastic augmentation is applied, avoiding unverified invariances to changes along the time or frequency axis.

Train for 30 epochs with batches of 16 and evaluate with batches of eight. AdamW uses weight decay 0.01. OneCycleLR increases the learning rate from $4 times 10^(-5)$ to $10^(-3)$ over approximately 30% of the steps and anneals it toward $4 times 10^(-10)$ with a cosine schedule. The small batch can limit same-class diversity even though each anchor has a paired positive. Validation and test cross-entropy are averaged by image. Select the minimum validation cross-entropy checkpoint and remove both projection branches for testing.
== Metrics and uncertainty
Accuracy is the fraction of correct predictions. Precision, recall and F1 are unweighted means of the six one-vs-rest class scores, with undefined scores set to zero. We use multiclass Matthews correlation (MCC) and unweighted Cohen’s kappa. Report mean and sample standard deviation across seeds separately from uncertainty arising from partition choice. For a prespecified model pair on independent test images, use the exact two-sided McNemar test on discordant predictions. Repeated observations of one image across seeds cannot be pooled as independent trials.
== Validation-only implementation check
We ran one epoch of MobileNetV3-Small CAFNET on the filename-blocked split with seed 11, $alpha=0.5$, $tau=0.07$ and the PyTorch MPS backend on an Apple M4. This check used a one-epoch learning-rate cycle, so it does not approximate the first epoch of the 30-epoch schedule. We used all 3,893 training images and 479 validation images. The test partition was withheld from model evaluation.

The saved checkpoint assigned every validation image to the two-blade rotor class, including all 80 combined scenes. It correctly classified 80 of 479 images (16.70%), with macro F1 of 0.0477 and MCC of zero. Validation CE was 1.8428 and the unweighted contrastive loss was 5.3882. Reloading the checkpoint reproduced these predictions. This diagnostic verifies the evaluation path and exposes a failure to discriminate classes under the abbreviated schedule. It provides no evidence of convergence. The results in Section 5.1 come from a separate historical experiment.
#pagebreak()
= Results
== Historical classification estimates
#caption[Table 3. Original DIAT-μSAT test estimates. P, R and F1 denote macro averages. CE denotes cross-entropy. The original run aggregation could not be reconstructed.]
#tab(8,[Model],[CE],[Accuracy],[P],[R],[F1],[MCC],[Kappa],
[ResNet18 full],[0.0248],[0.9938],[0.9939],[0.9938],[0.9938],[0.9926],[0.9926],
[ResNet18 SE],[0.0098],[0.9958],[0.9959],[0.9958],[0.9958],[0.9950],[0.9950],
[ResNet18 CAFNET],[0.0181],[0.9979],[0.9979],[0.9979],[0.9979],[0.9975],[0.9975],
[MobileNetV3-S full],[0.0898],[0.9835],[0.9842],[0.9834],[0.9833],[0.9804],[0.9802],
[MobileNetV3-S SE],[0.0670],[0.9856],[0.9857],[0.9854],[0.9854],[0.9828],[0.9827],
[MobileNetV3-S CAFNET],[0.0432],[0.9897],[0.9899],[0.9896],[0.9896],[0.9877],[0.9876])
In Table 3, SE denotes the original attention comparison, interpreted as the compact network trained with cross-entropy. This mapping follows the released architecture. The original per-run configurations are unavailable. Relative to SE, CAFNET gained 0.21 percentage points for ResNet18 and 0.41 for MobileNetV3-Small. At a nominal test size near 485 images, one prediction changes accuracy by about 0.21 points. These small differences do not establish statistical superiority.

ResNet18 CAFNET had higher CE than its SE counterpart despite higher accuracy. A small number of confident mistakes can increase CE. Establishing miscalibration requires prediction probabilities. The original code averaged batch means equally and included weighted contrastive loss in CAFNET validation but only CE in testing. We therefore omit the incompatible validation loss comparison. The original training description specifies five repetitions from shared initial weights. It provides neither seed dispersion nor the individual predictions needed for paired tests.
== Architecture audit
#caption[Table 4. Six-class networks, independently instantiated. Train and infer count parameters. MiB denotes FP32 parameter bytes divided by 2²⁰. GMAC denotes THOP estimates in billions per image.]
#tab(5,[Model],[Train],[Infer],[MiB],[GMAC],
[ResNet18 full],[11,179,590],[11,179,590],[42.647],[1.82352],
[ResNet18 cut],[2,784,326],[2,784,326],[10.621],[1.41200],
[ResNet18 CAFNET],[2,819,270],[2,794,566],[10.660],[1.41217],
[MobileNetV3-S full],[1,524,006],[1,524,006],[5.814],[0.06146],
[MobileNetV3-S cut],[190,814],[190,814],[0.728],[0.04012],
[MobileNetV3-S CAFNET],[195,886],[191,150],[0.729],[0.04015],
[ShuffleNetV2 ×1.0],[1,259,754],[1,259,754],[4.806],[0.15169],
[EfficientNet-B0],[4,015,234],[4,015,234],[15.317],[0.41387])
Table 4 isolates the source of compression. Relative to the plain cut, the two SE gates add 10,240 and 336 parameters. The projections add 24,704 and 4,736 during training. Their removal preserves the classification logits. Compared with full networks, estimated inference MACs decrease by 22.56% and 34.67%. The estimates use THOP counting rules and exclude unsupported operations. Parameter storage excludes buffers, serialization overhead and runtime activations.
#pagebreak()
== Latency and throughput
We measured eager FP32 forward passes on one Apple M4 CPU thread using macOS 27.0.1, PyTorch 2.9.0, torchvision 0.24.0 and ultralytics-thop 2.0.18. Each randomly initialized model ran in evaluation and inference modes with a resident zero tensor of shape 1 × 3 × 224 × 224. After 20 warm-up calls, we timed 100 calls separately using a monotonic high-resolution clock. Timings exclude decoding, preprocessing, transfer and postprocessing. FPS is 1,000 divided by mean latency in milliseconds.
#caption[Table 5. New M4 CPU measurements. SD describes variation across forward calls in one session.]
#tab(4,[Model],[Mean ± SD (ms)],[Median (ms)],[FPS],
[ResNet18 full],[14.450 ± 0.364],[14.505],[69.20],
[ResNet18 cut],[12.247 ± 0.355],[12.209],[81.65],
[ResNet18 CAFNET],[12.351 ± 0.379],[12.348],[80.96],
[MobileNetV3-S full],[10.454 ± 0.199],[10.441],[95.66],
[MobileNetV3-S cut],[7.076 ± 0.180],[7.096],[141.32],
[MobileNetV3-S CAFNET],[7.070 ± 0.174],[7.092],[141.44],
[ShuffleNetV2 ×1.0],[6.057 ± 0.315],[5.991],[165.09],
[EfficientNet-B0],[38.156 ± 1.306],[37.465],[26.21])
In Table 5, CAFNET reduced mean latency by 14.53% for ResNet18 and 32.37% for MobileNetV3-Small relative to the full models. The plain cuts produced similar timings. ShuffleNetV2 ran faster than either CAFNET model despite a higher estimated MAC count than compact MobileNetV3-Small.
#caption[Table 6. Historical hardware measurements. Arrows connect full and attention models. FPS changes use the recorded rates. Hardware identifies the host and does not establish the execution backend.]
#tab(5,[Host],[Backbone],[Latency (ms)],[FPS],[FPS gain],
[Windows / GTX 1650],[MobileNetV3-S],[11.100 → 8.057],[90.083 → 124.116],[37.8%],
[Windows / GTX 1650],[ResNet18],[38.905 → 28.924],[25.703 → 34.572],[34.5%],
[macOS / M4],[MobileNetV3-S],[30.595 → 14.152],[32.685 → 70.657],[116.2%],
[macOS / M4],[ResNet18],[10.444 → 9.198],[95.747 → 108.713],[13.5%],
[Workstation / RTX 3080],[MobileNetV3-S],[1.664 → 1.365],[600.807 → 732.369],[21.9%],
[Workstation / RTX 3080],[ResNet18],[0.867 → 0.827],[1153.273 → 1208.855],[4.8%])
The original forward method always computed both embeddings. Table 6 lacks records of the timed graph, batch size, precision, synchronization and warm-up. These data cannot be combined with Table 5. On the workstation, ResNet18 saved just 0.040 ms, or 4.6%. Full MobileNetV3-Small was slower than full ResNet18 on the historical M4 and workstation, reversing the ordering in Table 5. Memory traffic, depthwise kernel implementations and dispatch overhead could contribute. Without operator traces, no single cause can be identified.
#pagebreak()
= Discussion and conclusion
The most consequential design decision is where to stop the backbone. ResNet18 loses roughly three quarters of its inference parameters while retaining over three quarters of its estimated MACs. Earlier convolutions operate on larger maps, so removing late parameters need not save a proportional amount of arithmetic. MobileNetV3-Small removes both late blocks and a large classifier. Its compact model has fewer weights than ShuffleNetV2, yet has higher mean latency in our CPU measurement. A deployment decision therefore depends on the target runtime as well as the storage budget.

The original results place all ResNet18 variants near the dataset ceiling. The difference between the full and SE models combines changes in depth, classification head and attention. Only matched retraining can isolate these factors. A useful diagnostic is the rate at which combined rotor and bionic-bird scenes are assigned to either single-target class. That requires per-image predictions. Signal-to-noise analyses likewise require acquisition metadata. Neither quantity can be recovered from Table 3.

The training objective adds projection parameters and a pairwise similarity matrix with $(2B)^2$ entries. The inference measurements exclude this cost. Future measurements should include training time, peak memory, energy per image and full signal-processing latency on the intended device. The three computer platforms provide no evidence of embedded power consumption or field reliability.

In summary, the compact classifiers reduce measured parameter storage and CPU forward time. The historical accuracy estimates motivate a grouped replication with matched ablations and an independent radar dataset. They leave open whether the added supervision generalizes across recording sessions, sensors or biological targets.
#heading(numbering:none,level:2)[Declarations]
#text(size:9.5pt)[The authors declare no competing interests. Funding, ethics approval, consent and materials availability were listed as inapplicable. All three authors contributed equally to conceptualization, methodology, validation and manuscript review and editing. DIAT-μSAT is distributed through IEEE DataPort subject to access conditions. Code: #link("https://github.com/ozanpkr/CAFNET/")[github.com/ozanpkr/CAFNET].]
#heading(numbering:none,level:2)[References]
#set text(size:9.3pt)
#set par(leading:0.48em,spacing:0.55em,justify:false)
\[1\] DIAT-μSAT: Small Aerial Targets’ Micro-Doppler Signatures and Their Classification Using CNN. IEEE Geoscience and Remote Sensing Letters. #link("https://doi.org/10.1109/LGRS.2021.3102039")[doi:10.1109/LGRS.2021.3102039].

\[2\] Karahan, M. and Şanlıöz, Ş. G. Assessing the Reliability of Micro-Doppler Spectrogram Classification from the DIAT-μSAT JPEG Archive. Sensors 26, 5989 (2026). #link("https://doi.org/10.3390/s26195989")[doi:10.3390/s26195989].

\[3\] Park, J. and Park, J.-S. Classification of Small Drones Using Low-Uncertainty Micro-Doppler Signature Images and Ultra-Lightweight Convolutional Neural Network. IEEE TIP 33, 4870–4885 (2024). #link("https://doi.org/10.1109/TIP.2024.3388895")[doi:10.1109/TIP.2024.3388895].

\[4\] Kumawat, H. C., Chakraborty, M. and Raj, A. A. B. DIAT-RadSATNet. IEEE TIM 71, 1–11 (2022). #link("https://doi.org/10.1109/TIM.2022.3188050")[doi:10.1109/TIM.2022.3188050].

\[5\] Hu, J., Shen, L. and Sun, G. Squeeze-and-Excitation Networks. CVPR (2018).

\[6\] Wang, Q. et al. ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks. CVPR (2020).

\[7\] Khosla, P. et al. #link("https://papers.nips.cc/paper/2020/hash/d89a66c7c80a29b1bdbab0f2a1a94af8-Abstract.html")[Supervised Contrastive Learning]. NeurIPS 33 (2020).

\[8\] #link("https://elcvia.cvc.uab.cat/article/view/2132")[Channel Attention based CNN for Improving UAV Classification using Micro Doppler Spectogram Images]. Electronic Letters on Computer Vision and Image Analysis (2026).
