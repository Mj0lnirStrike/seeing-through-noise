# Seeing Through Noise

### How much visual information can disappear before a neural network stops recognizing what it sees?

**Seeing Through Noise** studies what happens to image classifiers when the evidence inside an image is progressively blurred, distorted, compressed, obscured, or corrupted. Instead of asking only whether a model is accurate on clean data, the project follows each model as visual information deteriorates and asks a harder question:

> **How long can a classifier keep recognizing an image as the visual evidence supporting its decision disappears?**

<p align="center">
  <img
    src="docs/assets/degradation_wall.gif"
    width="420"
    alt="A clean reference image surrounded by sixteen synchronized image degradations"
  >
</p>

<p align="center">
  <em>One image. Sixteen ways of losing visual information.</em>
</p>

The experiment evaluates three fine-tuned convolutional architectures—**ResNet18**, **MobileNetV3-Large**, and **EfficientNet-B0**—on held-out CIFAR-10 images. Every source image is evaluated clean and under **16 degradation families**, each with five ordered severity groups. The same degraded conditions are presented to every model so that differences can be compared directly.

Rather than forcing every corruption through one generic `severity` parameter, each degradation is controlled through interpretable parameters appropriate to that process. The five severity groups provide a common evaluation trajectory while preserving the mechanics of each corruption.

> *Note: The degradations used in this project are approximations of real-world effects rather than exact physical simulations. See the **Degradation gallery** below for visual examples and the limitations of each degradation.*

## Experiment at a glance

| | |
|---|---|
| **Dataset** | 6,000 held-out CIFAR-10 images |
| **Architectures** | EfficientNet-B0, MobileNetV3-Large, ResNet18 |
| **Degradation families** | 16 |
| **Severity groups** | minimal, mild, moderate, severe, extreme |
| **Evaluation conditions** | 81 per model: 1 clean + 16 × 5 degraded |
| **Recorded predictions** | 1,458,000 |
| **Primary robustness summary** | Accuracy integrated across the clean-to-extreme severity trajectory |
| **Additional analysis** | confidence, calibration, uncertainty, class-specific robustness, error transitions, cross-architecture agreement |

---
### Model preparation

All three architectures were fine-tuned on CIFAR-10 from their own ImageNet-pretrained weights using the same training setup for a fair comparison.

For this project, the full CIFAR-10 dataset was repartitioned using a fixed random seed into 80% training, 10% validation, and 10% held-out test sets, rather than using the dataset's original train/test split.

| Fine-tuning setting | Value |
|---|---:|
| Input size | 224 × 224 |
| Starting weights | ImageNet-pretrained weights for each architecture |
| Optimizer | AdamW |
| Learning rate | 1e-4 |
| Weight decay | 1e-4 |
| Batch size | 128 |
| Maximum epochs | 20 |
| Early-stopping patience | 5 epochs |
| Random seed | 42 |


## Robustness analysis

The clean benchmark initially suggests that the three classifiers are almost interchangeable: every model exceeds **95.9% accuracy**. Once the images begin to deteriorate, that impression disappears.

The main result is not that one architecture is universally robust. It is that **different degradations expose different weaknesses, at different severities, and sometimes reverse the clean-image ranking entirely**.

### 1. Clean accuracy is not robustness

EfficientNet-B0 is the strongest model on clean images, but it is not the strongest model once performance is integrated across the degradation trajectories.

<p align="center">
  <img
    src="docs/figures/clean_vs_robustness.png"
    width="720"
    alt="Clean accuracy compared with mean robustness AUC for the three architectures"
  >
</p>

| Model | Clean accuracy | Mean robustness AUC |
|---|---:|---:|
| EfficientNet-B0 | **97.08%** | 48.03 |
| MobileNetV3-Large | 95.93% | 48.32 |
| ResNet18 | 96.47% | **51.36** |

ResNet18 gives up about 0.6 percentage points of clean accuracy relative to EfficientNet-B0, yet finishes **3.33 robustness-AUC points higher** across the full degradation suite. A paired image-level bootstrap places that difference at **3.12 to 3.54 points** with 95% confidence. ResNet18 also exceeds MobileNetV3-Large by **3.04 points** with a 95% interval of **2.81 to 3.28**.

So the clean leaderboard is not the robustness leaderboard.

> **A model can be slightly better when the image is intact and substantially worse once the evidence begins to disappear.**

### 2. There is no universal “most robust” architecture

The degradation itself matters at least as much as the model.

<p align="center">
  <img
    src="docs/figures/degradation_difficulty.png"
    width="620"
    alt="Mean robustness AUC by degradation family"
  >
</p>

Some corruptions are tolerated surprisingly well. Averaged across architectures, **JPEG compression** retains a robustness AUC of about **95.13**, and **motion blur** remains above **82**. At the other end, **Gaussian blur** falls to about **21.85** and **Poisson noise** to **24.23**.

But difficulty alone is only half the story. The architecture-by-degradation view shows that some corruptions strongly separate the models while others barely distinguish them.

<p align="center">
  <img
    src="docs/figures/architecture_degradation_heatmap.png"
    width="620"
    alt="Robustness AUC for each architecture and degradation family"
  >
</p>

| Degradation | EfficientNet-B0 | MobileNetV3-Large | ResNet18 |
|---|---:|---:|---:|
| Poisson noise | 14.64 | 17.71 | **40.35** |
| Glass blur | 26.85 | 29.46 | **48.45** |
| Chromatic aberration | **59.77** | 57.00 | 50.13 |
| Motion blur | 81.91 | **82.41** | 82.38 |

Poisson noise is the clearest example. ResNet18 exceeds EfficientNet-B0 by **25.71 AUC points** and MobileNetV3-Large by **22.64**. Under glass blur, the gaps are similarly large.

Chromatic aberration reverses that ranking: EfficientNet-B0 beats ResNet18 by **9.64 points**. Motion blur does almost the opposite of all three examples—the models are effectively tied in practical terms, with only **0.03 points** separating MobileNetV3-Large and ResNet18.

This is the central architectural result:

> **Robustness is not a single property that one architecture simply has more of. It depends on the mechanism by which visual information is being destroyed.**

### 3. Failure has a shape

A single robustness score also hides *when* the failure happens.

<p align="center">
  <img
    src="docs/figures/failure_profiles.png"
    width="760"
    alt="Representative degradation trajectories showing different failure profiles"
  >
</p>

The trajectories reveal qualitatively different failure regimes:

- **Gaussian blur** produces an early catastrophic cliff. All three models lose roughly 73–75 percentage points between minimal and mild severity.
- **Motion blur** is tolerated for much longer, followed by a late collapse at the extreme setting.
- **Chromatic aberration** produces a more gradual deterioration rather than a single abrupt threshold.
- **Poisson noise** creates an architecture-specific failure regime: EfficientNet-B0 and MobileNetV3-Large deteriorate far earlier than ResNet18.

Two models can therefore end with similar overall scores while reaching failure through very different trajectories. The *location* and *shape* of the collapse are part of robustness, not just the final accuracy.

### 4. Confidence survives longer than correctness

As the images deteriorate, confidence does respond—but not nearly fast enough.

<p align="center">
  <img
    src="docs/figures/accuracy_vs_confidence.png"
    width="900"
    alt="Accuracy and mean confidence across degradation severity"
  >
</p>

At extreme severity, all three models are close to **20% accuracy**, but their average confidence remains much higher:

| Model | Extreme accuracy | Mean confidence | Confidence–accuracy gap |
|---|---:|---:|---:|
| EfficientNet-B0 | 19.86% | 55.39% | 35.53 pp |
| MobileNetV3-Large | 21.55% | 68.25% | **46.70 pp** |
| ResNet18 | 21.14% | 63.04% | 41.90 pp |

The problem is not that the models are completely unaware of deterioration. Confidence does fall. The problem is that **accuracy falls much faster**.

That mismatch appears directly in calibration error:

<p align="center">
  <img
    src="docs/figures/expected_calibration_error_by_severity.png"
    width="720"
    alt="Expected calibration error across degradation severity"
  >
</p>

All three models are well calibrated on clean data, with ECE below 3%. Under extreme degradation, ECE rises to **35.53% for EfficientNet-B0**, **46.70% for MobileNetV3-Large**, and **41.90% for ResNet18**.

Using a 90% confidence threshold reveals another useful distinction. The *fraction of errors* that are highly confident tends to fall with severity, but the total number of errors grows so quickly that high-confidence failures become much more common overall. At extreme severity, high-confidence errors account for roughly **11–18% of all predictions**, compared with about **1–2% on clean images**.

Yet degraded confidence is not completely useless.

<p align="center">
  <img
    src="docs/figures/uncertainty_error_detection_by_severity.png"
    width="900"
    alt="AUROC of uncertainty measures for detecting prediction errors across severity"
  >
</p>

Even at extreme severity, uncertainty remains better than random at separating correct from incorrect predictions. Entropy-based error-detection AUROC remains around **0.685 for EfficientNet-B0**, **0.718 for MobileNetV3-Large**, and **0.692 for ResNet18**.

So degradation damages two things differently:

> **Absolute confidence becomes badly calibrated, while relative uncertainty still retains some ability to rank which predictions are likely to be wrong.**

### 5. Severe errors are structured, not random

Degradation does not affect every CIFAR-10 class equally.

<p align="center">
  <img
    src="docs/figures/class_specific_robustness_by_architecture.png"
    width="700"
    alt="Class-specific robustness AUC by architecture"
  >
</p>

Averaged across architectures, **cat** is the most degradation-resistant class with a robustness AUC of about **73.1**, while **dog** is the weakest at about **36.1**. Architecture also interacts with class: for example, robustness on **bird** differs by more than 15 AUC points across the three models.

At extreme severity, the incorrect predictions become even more revealing. They do not spread uniformly across the ten classes. Instead, they collapse toward a small number of preferred outputs.

<p align="center">
  <img
    src="docs/figures/extreme_error_destination_distribution_by_architecture.png"
    width="900"
    alt="Distribution of erroneous predicted classes at extreme degradation for each architecture"
  >
</p>

For every architecture, more than **81% of extreme errors** fall into just three predicted classes: **cat, bird, and airplane**. But the dominant attractor is architecture-specific:

- EfficientNet-B0 most often collapses toward **bird**.
- MobileNetV3-Large collapses overwhelmingly toward **cat**.
- ResNet18 also favours **cat**, with **bird** as a strong secondary destination.

The direction of failure can change again when the degradation changes. Under **extreme Poisson noise**, the dominant erroneous prediction is **dog for EfficientNet-B0**, **cat for MobileNetV3-Large**, and **bird for ResNet18**.

The model is therefore not merely becoming “less accurate.” Its representation is being pushed into **structured, degradation-dependent failure states**.

<details>
<summary><strong>Supporting error-transition analysis</strong></summary>

<br>

<p align="center">
  <img
    src="docs/figures/extreme_degradation_error_transitions.png"
    width="720"
    alt="True-to-predicted class transitions among extreme degradation errors"
  >
</p>

The pooled transition matrix shows that the attractor behaviour is not limited to semantically similar classes. Under extreme degradation, large fractions of errors from birds, frogs, dogs, deer, airplanes, horses, automobiles, trucks, and ships are redirected toward **cat**. This makes the failure pattern substantially more structured than ordinary class confusion.

<p align="center">
  <img
    src="docs/figures/error_prediction_concentration_by_severity.png"
    width="720"
    alt="Concentration of errors in the most common erroneous predicted class by severity"
  >
</p>

The concentration itself also evolves differently by architecture. MobileNetV3-Large becomes increasingly dominated by a cat attractor, ResNet18 develops that concentration later, and EfficientNet-B0 changes its dominant destination from cat toward bird at high severity.

</details>

### 6. Architecture matters most in the transition between recognition and collapse

The final question is whether the models fail on the *same images*.

<p align="center">
  <img
    src="docs/figures/cross_architecture_agreement_by_severity.png"
    width="840"
    alt="Cross-architecture agreement in the number of models correctly classifying each sample"
  >
</p>

The answer changes with severity.

At low degradation, the architectures mostly **succeed together**. At extreme degradation, they increasingly **fail together**. Between those regimes, however, a substantial fraction of images are recognized by only one or two architectures.

That middle region is where architectural choice matters most.

<p align="center">
  <img
    src="docs/figures/architecture_specific_success_by_severity.png"
    width="740"
    alt="Frequency with which each architecture is uniquely correct across severity"
  >
</p>

ResNet18 stands out in the transition regime. At **mild severity**, it is the *only* correct architecture on about **10.14% of all evaluated sample-condition pairs**, compared with **2.51% for EfficientNet-B0** and **2.72% for MobileNetV3-Large**. Among cases where exactly one model survives, ResNet18 accounts for roughly two thirds at this severity.

That advantage is not evenly distributed across corruptions.

<p align="center">
  <img
    src="docs/figures/architecture_specific_success_by_degradation.png"
    width="650"
    alt="Architecture-specific unique success rate by degradation family"
  >
</p>

Under **Poisson noise**, ResNet18 alone succeeds on **27.54%** of degraded sample-condition evaluations while both other models fail. Under **glass blur**, that unique-success rate is **18.93%**.

These are the same degradations where ResNet18 showed the largest robustness-AUC advantages earlier. The aggregate and per-sample analyses therefore point to the same explanation:

> **ResNet18's robustness advantage is not just a slightly better average. For particular degradations, it is genuinely rescuing images that the other architectures have already lost.**

The broader pattern is equally important. Once the corruption becomes destructive enough, architectural complementarity shrinks because all three models increasingly fail on the same samples.

### Statistical validation

The main architecture comparisons were evaluated with **10,000 paired bootstrap resamples at the image level**. Resampling `sample_id` rather than individual prediction rows preserves the fact that every model was tested on the same underlying images and keeps each image's full degradation trajectory together.

| Comparison | Robustness-AUC difference | 95% paired-bootstrap CI |
|---|---:|---:|
| Overall: ResNet18 − EfficientNet-B0 | **+3.33** | **[3.12, 3.54]** |
| Overall: ResNet18 − MobileNetV3-Large | **+3.04** | **[2.81, 3.28]** |
| Poisson noise: ResNet18 − EfficientNet-B0 | **+25.71** | **[25.04, 26.35]** |
| Glass blur: ResNet18 − EfficientNet-B0 | **+21.59** | **[20.99, 22.20]** |
| Chromatic aberration: EfficientNet-B0 − ResNet18 | **+9.64** | **[8.77, 10.52]** |
| Motion blur: MobileNetV3-Large − ResNet18 | +0.03 | **[-0.43, 0.47]** |

The confidence intervals reinforce the descriptive story rather than replacing it: some architecture effects are large and stable, some reverse direction under a different corruption, and some are practically negligible.

---

## What the experiment shows

The results point to a more useful view of robustness than a single clean accuracy number:

1. **Clean accuracy does not predict degradation robustness.** EfficientNet-B0 wins on clean images; ResNet18 wins across the full corruption suite.
2. **There is no universal architecture ranking.** Poisson noise and glass blur strongly favour ResNet18, chromatic aberration favours EfficientNet-B0, and motion blur barely separates the models.
3. **Failure thresholds depend on the corruption.** Some degradations create early cliffs, others late collapse, and others gradual deterioration.
4. **Confidence deteriorates more slowly than accuracy.** Calibration becomes poor under severe degradation even though uncertainty ranking remains partially useful.
5. **Failure is structured.** Classes differ in robustness, errors concentrate into architecture-specific prediction attractors, and the architectures show the greatest complementarity in the transition between shared success and shared failure.

> **The practical lesson is not simply to choose the model with the highest clean score. Robustness depends on what can go wrong with the input—and different architectures fail in meaningfully different ways.**

---
## Degradation gallery

Each degradation is shown using two different parameter configurations. The paired GIFs illustrate how changing parameter ranges, interpolation paths and fixed settings can substantially alter the visual behaviour of the same degradation function. These are qualitative demonstrations rather than strictly controlled comparisons. Some pairs also use different source images, so visual differences should not be attributed exclusively to parameter changes.

### Gaussian blur

**Effect:** Replaces each pixel with a Gaussian-weighted average of its neighbourhood, progressively suppressing fine spatial detail.

**Related conditions:** Defocus, limited optical resolution, sensor integration and smoothing during preprocessing.

**Limitations:** Real defocus uses a lens-dependent point-spread function and may vary with scene depth, aperture, wavelength and image position.

<table>
  <tr>
    <th align="center">Configuration A</th>
    <th align="center">Configuration B</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/degradation_gifs/gaussian_blur_frog.gif" width="300" alt="Gaussian blur progression applied to a frog">
    </td>
    <td align="center">
      <img src="docs/assets/degradation_gifs/bird_gaussian_blur.gif" width="300" alt="Alternative Gaussian blur progression applied to a bird">
    </td>
  </tr>
</table>

---

### Motion blur

**Effect:** Spreads image content along a directional line whose length, angle and width represent movement during exposure.

**Related conditions:** Camera shake, moving subjects, vehicle-mounted cameras and longer exposures.

**Limitations:** The implementation assumes spatially uniform linear motion. Real motion can accelerate, rotate, curve, vary between objects and introduce occlusions.

<table>
  <tr>
    <th align="center">Configuration A</th>
    <th align="center">Configuration B</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/degradation_gifs/motion_blur_truck.gif" width="300" alt="Motion blur progression applied to a truck">
    </td>
    <td align="center">
      <img src="docs/assets/degradation_gifs/truck_motion_blur.gif" width="300" alt="Alternative motion blur progression applied to a truck">
    </td>
  </tr>
</table>

---

### Zoom blur

**Effect:** Averages progressively magnified copies of an image around a selected optical centre, producing radial trails.

**Related conditions:** Changing focal length during exposure or rapidly moving the camera toward a subject.

**Limitations:** Real zoom blur also depends on scene depth, camera translation, exposure timing, lens behaviour and occlusion.

<table>
  <tr>
    <th align="center">Configuration A</th>
    <th align="center">Configuration B</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/degradation_gifs/zoom_blur_bird.gif" width="300" alt="Zoom blur progression applied to a bird">
    </td>
    <td align="center">
      <img src="docs/assets/degradation_gifs/bird1_zoom_blur.gif" width="300" alt="Alternative off-centre zoom blur progression applied to a bird">
    </td>
  </tr>
</table>

---

### Glass blur

**Effect:** Exchanges nearby pixels between smoothing operations, creating irregular local displacement and softened detail.

**Related conditions:** Its appearance can loosely resemble viewing a scene through textured, frosted or uneven glass.

**Limitations:** This is a computational corruption rather than a physical refraction model. Real glass can produce structured refraction, reflection, scattering and focus changes.

<table>
  <tr>
    <th align="center">Configuration A</th>
    <th align="center">Configuration B</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/degradation_gifs/glass_blur_horse.gif" width="300" alt="Glass blur progression applied to a horse">
    </td>
    <td align="center">
      <img src="docs/assets/degradation_gifs/horse_glass_blur.gif" width="300" alt="Alternative glass blur progression applied to a horse">
    </td>
  </tr>
</table>

---

### Poisson noise

**Effect:** Samples pixel intensities according to a Poisson distribution, approximating variation in the number of photons detected by an imaging sensor.

**Related conditions:** Low-light photography, astronomy, microscopy, medical imaging and short-exposure acquisition.

**Limitations:** Real camera noise also includes read noise, dark current, fixed-pattern noise, gain effects, clipping, demosaicing and denoising.

<table>
  <tr>
    <th align="center">Configuration A</th>
    <th align="center">Configuration B</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/degradation_gifs/poisson_noise_automobile.gif" width="300" alt="Poisson noise progression applied to an automobile">
    </td>
    <td align="center">
      <img src="docs/assets/degradation_gifs/car_poisson_noise.gif" width="300" alt="Alternative Poisson noise progression applied to a car">
    </td>
  </tr>
</table>

---

### Defective sensor

**Effect:** Applies a persistent sensor profile containing dead, hot and stuck pixels, defective rows and columns, and exposure- and temperature-dependent dark-current response. A stable profile seed preserves defect locations throughout the progression.

**Related conditions:** Manufacturing defects, sensor ageing, radiation exposure, heat, electrical faults and long exposures.

**Limitations:** The model simplifies sensor electronics, colour-filter arrays, calibration procedures, temporal variation and in-camera correction.

<table>
  <tr>
    <th align="center">Configuration A</th>
    <th align="center">Configuration B</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/degradation_gifs/defective_sensor_cat.gif" width="300" alt="Persistent defective-sensor progression applied to a cat">
    </td>
    <td align="center">
      <img src="docs/assets/degradation_gifs/cat_defective_sensor.gif" width="300" alt="Alternative row- and column-focused defective-sensor progression applied to a cat">
    </td>
  </tr>
</table>

---

### Fog

**Effect:** Attenuates scene radiance and adds scattered atmospheric light, with optional spatial variation and optical blur.

**Related conditions:** Fog, mist, haze, smoke, dust and other suspended particles that reduce outdoor visibility.

**Limitations:** Without an accurate depth map, the simulation cannot reproduce the full distance dependence of atmospheric scattering.

<table>
  <tr>
    <th align="center">Configuration A</th>
    <th align="center">Configuration B</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/degradation_gifs/fog_deer.gif" width="300" alt="Fog progression applied to a deer">
    </td>
    <td align="center">
      <img src="docs/assets/degradation_gifs/deer_fog.gif" width="300" alt="Alternative fog progression applied to a deer">
    </td>
  </tr>
</table>

---

### Wet-lens contamination

**Effect:** Places persistent droplets and streaks on the simulated lens plane. They locally refract and defocus image content, darken their edges, introduce highlights and optionally add haze.

**Related conditions:** Rain, condensation, splashes and water attached to a camera lens, windshield or protective cover.

**Limitations:** The simulation does not fully model fluid movement, lens curvature, illumination, focus, droplet merging, evaporation or temporal behaviour.

<table>
  <tr>
    <th align="center">Configuration A</th>
    <th align="center">Configuration B</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/degradation_gifs/wet_lens_contamination_airplane.gif" width="300" alt="Wet-lens contamination progression applied to an airplane">
    </td>
    <td align="center">
      <img src="docs/assets/degradation_gifs/dog_wet_lens_contamination.gif" width="300" alt="Alternative large-droplet wet-lens contamination progression applied to a dog">
    </td>
  </tr>
</table>

---

### JPEG compression

**Effect:** Encodes and decodes the image using lossy JPEG compression. Low quality settings remove detail and introduce blocking, ringing and colour artifacts.

**Related conditions:** Web images, social-media uploads, archived photographs and repeatedly transmitted image files.

**Limitations:** The artifacts depend on the encoder, quantization tables, chroma subsampling, resizing, recompression and compression-grid alignment.

<table>
  <tr>
    <th align="center">Configuration A</th>
    <th align="center">Configuration B</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/degradation_gifs/jpeg_compression_ship.gif" width="300" alt="JPEG compression progression applied to a ship">
    </td>
    <td align="center">
      <img src="docs/assets/degradation_gifs/plane_jpeg_compression.gif" width="300" alt="Alternative JPEG compression progression applied to a plane">
    </td>
  </tr>
</table>

---

### Pixelation

**Effect:** Reduces spatial resolution and restores the original dimensions using nearest-neighbour enlargement, producing visible square or rectangular blocks.

**Related conditions:** Low-resolution sensors, digital zoom, enlarged thumbnails and aggressive downsampling.

**Limitations:** Real low-resolution acquisition also involves optical blur, sensor noise, demosaicing, antialiasing and compression.

<table>
  <tr>
    <th align="center">Configuration A</th>
    <th align="center">Configuration B</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/degradation_gifs/pixelation_dog.gif" width="300" alt="Square pixelation progression applied to a dog">
    </td>
    <td align="center">
      <img src="docs/assets/degradation_gifs/frog_pixelation.gif" width="300" alt="Alternative rectangular pixelation progression applied to a frog">
    </td>
  </tr>
</table>

---

### Colour quantization

**Effect:** Restricts each colour channel to a smaller number of representable values. As the number of available red, green and blue levels decreases, smooth gradients collapse into bands and colours become increasingly posterized.

**Related conditions:** Low-bit-depth sensors, limited analogue-to-digital conversion, palette-based image formats, embedded imaging systems and aggressive colour reduction.

**Limitations:** Uniform channel quantization does not reproduce the complete response of a particular sensor, analogue-to-digital converter, tone curve or colour-processing pipeline. Ordered dithering can conceal some band boundaries but introduces its own spatial pattern.

<table>
  <tr>
    <th align="center">Configuration A</th>
    <th align="center">Configuration B</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/degradation_gifs/color_quantization_random_test.gif" width="300" alt="Colour-quantization progression applied to a randomly selected CIFAR-10 test image">
    </td>
    <td align="center">
      <img src="docs/assets/degradation_gifs/cat2_color_quantization.gif" width="300" alt="Alternative colour-quantization progression applied to a cat">
    </td>
  </tr>
</table>

---

### Chromatic aberration

**Effect:** Displaces red and blue channels independently and can introduce radial displacement around an optical centre, producing coloured fringes near high-contrast edges.

**Related conditions:** Wavelength-dependent lens refraction, particularly near image boundaries or in imperfect optical systems.

**Limitations:** The model approximates channel separation but does not reproduce a complete wavelength-dependent optical, focus and demosaicing pipeline.

<table>
  <tr>
    <th align="center">Configuration A</th>
    <th align="center">Configuration B</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/degradation_gifs/chromatic_aberration_automobile.gif" width="300" alt="Chromatic aberration progression applied to an automobile">
    </td>
    <td align="center">
      <img src="docs/assets/degradation_gifs/car1_chromatic_aberration.gif" width="300" alt="Alternative diagonal chromatic aberration progression applied to a car">
    </td>
  </tr>
</table>

---

### Elastic transform

**Effect:** Uses smooth random displacement fields to bend and stretch local image regions while retaining spatial continuity. A stable seed preserves the underlying displacement pattern while its magnitude changes.

**Related conditions:** Non-rigid tissue, soft materials, document warping, turbulent media and registration errors.

**Limitations:** The random field is not constrained by anatomy, object boundaries or material mechanics and may deform rigid structures unrealistically.

<table>
  <tr>
    <th align="center">Configuration A</th>
    <th align="center">Configuration B</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/degradation_gifs/elastic_transform_deer.gif" width="300" alt="Elastic transformation progression applied to a deer">
    </td>
    <td align="center">
      <img src="docs/assets/degradation_gifs/deer1_elastic_transform.gif" width="300" alt="Alternative elastic transformation progression applied to a deer">
    </td>
  </tr>
</table>

---

### Ripple distortion

**Effect:** Applies sinusoidal horizontal and vertical displacement fields controlled by amplitude, wavelength and phase.

**Related conditions:** Imaging through moving water, vibration, flexible surfaces, heat turbulence and periodic scanning errors.

**Limitations:** Sinusoidal displacement is more regular than real water or atmospheric turbulence, which is generally multiscale, time-varying and depth-dependent.

<table>
  <tr>
    <th align="center">Configuration A</th>
    <th align="center">Configuration B</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/degradation_gifs/ripple_distortion_frog.gif" width="300" alt="Ripple distortion progression applied to a frog">
    </td>
    <td align="center">
      <img src="docs/assets/degradation_gifs/dog1_ripple_distortion.gif" width="300" alt="Alternative phase-changing ripple distortion progression applied to a dog">
    </td>
  </tr>
</table>

---

### Rolling shutter

**Effect:** Applies scan-line-dependent skew and sinusoidal wobble along either a vertical or horizontal sensor-readout axis.

**Related conditions:** Sequential sensor readout in CMOS phones, webcams, drones, vehicle cameras and machine-vision systems.

**Limitations:** The model does not reconstruct complete camera and object motion. Real artifacts depend on exposure duration, readout speed, camera motion, scene depth and independently moving objects.

<table>
  <tr>
    <th align="center">Configuration A</th>
    <th align="center">Configuration B</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/degradation_gifs/rolling_shutter_truck.gif" width="300" alt="Vertical rolling-shutter progression applied to a truck">
    </td>
    <td align="center">
      <img src="docs/assets/degradation_gifs/planes1_rolling_shutter.gif" width="300" alt="Alternative horizontal rolling-shutter progression applied to planes">
    </td>
  </tr>
</table>

---

### Codec packet loss

**Effect:** Groups ordered macroblocks into simulated transmission packets, removes selected packets and reconstructs affected blocks using a configurable concealment strategy.

**Related conditions:** Packet loss, burst errors and incomplete compressed-image or video transmission over unreliable communication channels.

**Limitations:** This is a structured simulation rather than an implementation of one particular codec. Real artifacts depend on codec syntax, prediction dependencies, entropy coding, packetization and decoder behaviour.

<table>
  <tr>
    <th align="center">Configuration A</th>
    <th align="center">Configuration B</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/degradation_gifs/codec_packet_loss_bird.gif" width="300" alt="Codec packet-loss progression applied to a bird">
    </td>
    <td align="center">
      <img src="docs/assets/degradation_gifs/ship_codec_packet_loss.gif" width="300" alt="Alternative chroma packet-loss progression applied to a ship">
    </td>
  </tr>
</table>

## Reproducing the workflow

The project workflow is organized as:

```text
prepare_data.py
      ↓
train_models.py
      ↓
evaluate_robustness.py
      ↓
build_analysis_dataset.py
      ↓
result_analysis.ipynb
```
## Key terms

- **Robustness AUC (area under the curve):** summarizes how well a model retains accuracy across the clean-to-extreme degradation trajectory. A higher value means that accuracy remains stronger for longer as visual information is removed. In this project, robustness AUC refers to the area under the **accuracy-versus-severity** curve; it is not ROC-AUC.

- **AUROC (area under the receiver operating characteristic curve):** used here to measure how well an uncertainty score separates correct from incorrect predictions. An AUROC of 0.5 corresponds to random ranking, while 1.0 represents perfect separation.

- **ECE (expected calibration error):** measures how closely a model's confidence matches its observed accuracy. Lower values indicate better calibration.

- **Percentage point (pp):** an absolute difference between percentages. For example, 60% confidence versus 20% accuracy is a 40 percentage-point gap.

- **Paired bootstrap confidence interval:** an uncertainty interval estimated by repeatedly resampling the same underlying images and recomputing the difference between models. Pairing preserves the fact that the architectures were evaluated on the same samples.

- **Prediction attractor:** a class toward which a model disproportionately collapses when degradation becomes severe. For example, a model may begin predicting `cat` for many visually unrelated images.


## References

- **Dataset:** [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)
- **Model implementations:** [torchvision](https://docs.pytorch.org/vision/stable/models.html) — ResNet18, MobileNetV3-Large, EfficientNet-B0
- **Framework:** [PyTorch](https://pytorch.org/)

The full degradation and robustness analysis is available in the project notebook and generated result files included in this repository.