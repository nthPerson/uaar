// Builds report/final_report.docx: the final report (eleven sections of the course handout,
// 7 pages, US Letter, 1 inch margins, 11 pt).
//   uv run python report/build/report_figures.py        (the two generated figures)
//   NODE_PATH=<folder with node_modules> node report/build/report.js
// Numbers: reports/tables/scores_by_protocol.csv (benchmark), reports/finetune/*/report.md and
// docs/decisions.md 2026-12-01 and 2026-12-02 (wearable), docs/data-pipeline.md (dataset).
// Yellow highlight marks what the authors still have to fill in or confirm.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, AlignmentType, WidthType,
  BorderStyle, ImageRun, Footer, PageNumber, VerticalAlign, LevelFormat, HighlightColor,
  Math: M, MathRun, MathFraction, MathSum, MathSubScript, MathFunction,
} = require("docx");

const FONT = "Times New Roman";
const BODY = 22, SMALL = 19; // half-points: 11 pt body, 9.5 pt tables and captions
const RULE = "8A8A8A";
const ASSETS = path.join(__dirname, "..", "assets");
const PAGE_W = 9360; // text width in DXA (6.5 in)

// ---- Text helpers ------------------------------------------------------------------------------
/** Inline markup: **bold**, //italic//, __italic subscript__, ^^superscript^^,
 *  ==highlight== (to be filled in by the authors). */
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*.+?\*\*|\/\/.+?\/\/|==.+?==|__.+?__|\^\^.+?\^\^)/g;
  for (const part of text.split(re)) {
    if (!part) continue;
    if (part.startsWith("**")) out.push(new TextRun({ text: part.slice(2, -2), bold: true, ...base }));
    else if (part.startsWith("//")) out.push(new TextRun({ text: part.slice(2, -2), italics: true, ...base }));
    else if (part.startsWith("__")) out.push(new TextRun({ text: part.slice(2, -2), italics: true, subScript: true, ...base }));
    else if (part.startsWith("^^")) out.push(new TextRun({ text: part.slice(2, -2), superScript: true, ...base }));
    else if (part.startsWith("==")) out.push(new TextRun({ text: part.slice(2, -2), highlight: HighlightColor.YELLOW, ...base }));
    else out.push(new TextRun({ text: part, ...base }));
  }
  return out;
}
const p = (text, opts = {}) => new Paragraph({ spacing: { after: 90 }, ...opts, children: runs(text) });
const h1 = (text) => new Paragraph({
  keepNext: true, spacing: { before: 150, after: 60 },
  children: [new TextRun({ text, bold: true, size: 24 })],
});
const h2 = (text) => new Paragraph({
  keepNext: true, spacing: { before: 60, after: 40 },
  children: [new TextRun({ text, bold: true, italics: true })],
});
const caption = (text, opts = {}) => new Paragraph({
  spacing: { before: 40, after: 100 }, ...opts, children: runs(text, { size: SMALL }),
});
const bullet = (text) => new Paragraph({
  numbering: { reference: "bullets", level: 0 }, spacing: { after: 30 }, children: runs(text),
});
const centered = (children) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 90 }, children });

function image(file, widthIn) {
  const data = fs.readFileSync(path.join(ASSETS, file));
  const [w, h] = imageSize(data, file);
  return new ImageRun({
    type: file.endsWith(".png") ? "png" : "jpg", data,
    transformation: { width: Math.round(widthIn * 96), height: Math.round((widthIn * 96 * h) / w) },
  });
}
/** Pixel size of a PNG or JPEG without a dependency. */
function imageSize(buf, file) {
  if (file.endsWith(".png")) return [buf.readUInt32BE(16), buf.readUInt32BE(20)];
  let i = 2;
  while (i < buf.length) {
    const marker = buf[i + 1], len = buf.readUInt16BE(i + 2);
    if (marker >= 0xc0 && marker <= 0xc3) return [buf.readUInt16BE(i + 7), buf.readUInt16BE(i + 5)];
    i += 2 + len;
  }
  throw new Error(`no size in ${file}`);
}
const figure = (file, widthIn) => new Paragraph({
  alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 40, after: 0 }, children: [image(file, widthIn)],
});

// ---- Tables ------------------------------------------------------------------------------------
const NONE = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const LINE = { style: BorderStyle.SINGLE, size: 6, color: RULE };
const HAIR = { style: BorderStyle.SINGLE, size: 2, color: "C8C8C8" };

/** A ruled table: header row in bold, horizontal rules only. `align[i]` is "r" for numbers. */
function table(widths, rows, align = []) {
  const total = widths.reduce((a, c) => a + c, 0);
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths, alignment: AlignmentType.CENTER,
    rows: rows.map((cells, r) => new TableRow({
      cantSplit: true, tableHeader: r === 0,
      children: cells.map((text, i) => new TableCell({
        width: { size: widths[i], type: WidthType.DXA },
        verticalAlign: VerticalAlign.CENTER,
        margins: { top: 25, bottom: 25, left: 70, right: 70 },
        borders: {
          left: NONE, right: NONE,
          top: r === 0 ? LINE : r === 1 ? LINE : HAIR,
          bottom: r === rows.length - 1 ? LINE : NONE,
        },
        children: [new Paragraph({
          keepNext: r < rows.length - 1,
          alignment: align[i] === "r" ? AlignmentType.RIGHT : AlignmentType.LEFT,
          children: runs(text, { size: SMALL, bold: r === 0 }),
        })],
      })),
    })),
  });
}

/** Text on the left, a figure with its caption on the right; no borders. */
function beside(leftChildren, rightChildren, rightIn) {
  const right = Math.round(rightIn * 1440), left = PAGE_W - right;
  const cell = (children, width, margins) => new TableCell({
    width: { size: width, type: WidthType.DXA }, verticalAlign: VerticalAlign.TOP, margins,
    borders: { top: NONE, bottom: NONE, left: NONE, right: NONE }, children,
  });
  return new Table({
    width: { size: PAGE_W, type: WidthType.DXA }, columnWidths: [left, right],
    borders: { top: NONE, bottom: NONE, left: NONE, right: NONE, insideHorizontal: NONE, insideVertical: NONE },
    rows: [new TableRow({ children: [
      cell(leftChildren, left, { top: 0, bottom: 0, left: 0, right: 160 }),
      cell(rightChildren, right, { top: 0, bottom: 0, left: 60, right: 0 }),
    ] })],
  });
}

// ---- Equations ---------------------------------------------------------------------------------
const mr = (t) => new MathRun(t);
const sub = (a, b) => new MathSubScript({ children: [mr(a)], subScript: [mr(b)] });
const frac = (a, b) => new MathFraction({ numerator: [mr(a)], denominator: [mr(b)] });
const sum = (children, lo, hi) => new MathSum({ children, subScript: [mr(lo)], superScript: [mr(hi)] });
const log = (children) => new MathFunction({ name: [mr("log")], children });
const eqNo = (n) => new TextRun({ text: `  (${n})` });

const eqRule = new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after: 90 },
  children: [...runs("output(//x//) = //ŷ//(//x//)  if  //u//(//x//) ≤ //τ//, and “unknown”  if  //u//(//x//) > //τ//"), eqNo(1)],
});
const eqMC = centered([
  new M({ children: [
    sub("p̄", "k"), mr(" = "), frac("1", "T"), sum([sub("p", "t,k")], "t=1", "T"), mr(", u(x) = H(p̄) = −"),
    sum([sub("p̄", "k"), log([sub("p̄", "k")])], "k=1", "K"), mr(", MI = H(p̄) − "),
    frac("1", "T"), sum([mr("H("), sub("p", "t"), mr(")")], "t=1", "T"),
  ] }),
  eqNo(2),
]);
const eqEDL = centered([
  new M({ children: [
    sub("α", "k"), mr(" = "), sub("e", "k"), mr(" + 1, S = "), sum([sub("α", "k")], "k=1", "K"),
    mr(", "), sub("p̂", "k"), mr(" = "), new MathFraction({ numerator: [sub("α", "k")], denominator: [mr("S")] }),
    mr(", u(x) = "), frac("K", "S"),
  ] }),
  eqNo(3),
]);

// ---- Content -----------------------------------------------------------------------------------
const title = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 }, children: [new TextRun({ text: "Uncertainty-Aware Activity Recognition", bold: true, size: 30 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 20 }, children: runs("Robert Ashe and Sirena Rocca") }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: runs("CompE 510, Fall 2026 · Final project report · December 2026") }),
];

const intro = [
  h1("1. Introduction"),
  p("Wrist-worn devices that log workouts rely on a classifier that turns accelerometer and gyroscope signals into exercise names. The classifier is trained on a fixed list of exercises, but in use it sees everything else its wearer does: other exercises, walking, resting. A standard classifier must answer with one of its classes, so on an unfamiliar movement it is often confidently wrong, and so is the workout log."),
  p("This project asks how to make an exercise recognizer able to say “unknown”. We compare four ways of measuring a model’s uncertainty, two taught in class and two new to us, on RecoFit, a public dataset of gym exercises, and we test on people and on exercises that the models never saw. The main finding is that uncertainty scores alone are not enough: models trained on four exercises still accept 60 to 65% of the windows of exercises they were never shown. Showing the models other movement during training, with the target “be uncertain here”, brings this to 5 to 6% at the same accuracy on the known exercises (0.96). We also built a wrist wearable and a live web application that runs the models on its sensor stream."),
];

const related = [
  h1("2. Related Work"),
  h2("a. Summary of the literature"),
  p("Morris et al. [1] introduced RecoFit, a system that uses an arm-worn inertial sensor to find exercise periods, recognize the exercise and count repetitions; its public recordings are our dataset. Hendrycks and Gimpel [2] proposed the maximum softmax probability as a baseline for detecting misclassified and out-of-distribution inputs. Gal and Ghahramani [3] read dropout training as approximate Bayesian inference, so that a network trained with dropout gives model uncertainty without being changed: several stochastic forward passes are averaged (MC Dropout). Sensoy et al. [4] place a Dirichlet distribution on the class probabilities and train a deterministic network to output the evidence for it (evidential deep learning, EDL), and report improved detection of out-of-distribution inputs. Hendrycks et al. [5] train detectors against an auxiliary set of outliers (outlier exposure); for a softmax classifier the added loss is the cross-entropy between the uniform distribution and the prediction on an outlier. Closest to our task, Huo et al. [6] quantify uncertainty for wearable activity recognition with a context-aware mixture of deep models and a maximum-entropy uncertainty measure, let the model refuse to predict above an uncertainty threshold, and test on contexts held out as unknown."),
  h2("b. How our approach differs"),
  p("We propose no new uncertainty method. We put four existing ones under one protocol on arm-worn exercise data and ask: can the score alone reject unfamiliar movement, or must the model be shown such movement in training? Our unknowns are real held-out exercises and non-exercise movement from people never seen in training, recorded with the same sensor, and not a second dataset. An explicit “Other” class serves as a reference for the taught models. Unlike [6], we keep one small network for all methods, so they differ only in how the uncertainty is produced, and we run them live on our own wearable."),
];

const formulation = [
  h1("3. Problem Formulation"),
  p("**Given.** Windows //x// ∈ ℝ^^6×100^^: 2 s of three-axis accelerometer and three-axis gyroscope signal sampled at 50 Hz, each with a label //y// ∈ {1, …, //K//} from //K// = 4 known exercises (dumbbell curl, shoulder press, lateral raise, jumping jacks), recorded from a set of training people. Optionally, unlabelled “background” windows of other movement from the same people."),
  p("**Goal.** Give each window a predicted exercise //ŷ//(//x//) and an uncertainty score //u//(//x//), and answer", { spacing: { after: 40 }, keepNext: true }),
  eqRule,
  p("It should name the known exercises correctly and answer “unknown” for every other movement."),
  p("**Constraints.** (i) The test people appear in neither training nor validation data. (ii) The unknown test exercises are not seen in any form during training. (iii) The threshold //τ// is set on validation data only, to keep 95% of the known validation windows. (iv) One decision per 2 s window, fast enough for live use."),
  p("**Measures.** //Known accuracy//: correct labels on known test windows, before rejection. //Known kept//: the share of known test windows with //u// ≤ //τ//. //Unknown exercises accepted// (our headline measure) and //non-exercise accepted//: the share of those windows with //u// ≤ //τ//. The AUROC of //u// between known and unknown-exercise windows does not depend on //τ//."),
];

const methods = [
  h1("4. Methods"),
  beside(
    [
      p("Figure 1 shows the pipeline and Table 1 the four methods. Logistic regression works on 102 handcrafted features per window: twelve statistics (such as mean, percentiles and dominant frequency) for each of the six axes and the two magnitudes, plus six correlations between axes. The three neural methods share one small 1-D convolutional network (three convolution layers, global average pooling, two fully connected layers with dropout 0.3; about 28,000 parameters), so they differ only in how the uncertainty is produced."),
      p("**Logistic regression and the softmax network (taught in class).** Both output class probabilities //p//__k__(//x//). The prediction is the most probable class and the uncertainty is //u//(//x//) = 1 − max__k__ //p//__k__(//x//), the baseline of [2]. Logistic regression is multinomial with an L2 penalty whose strength is chosen by cross-validation over the training people. The network is trained with class-weighted cross-entropy."),
    ],
    [figure("UAAR_pipeline.png", 2.05), caption("**Figure 1.** The pipeline: windows of sensor data, four models, and a threshold on each model’s uncertainty score.")],
    2.2,
  ),
  p("**MC Dropout (Sirena’s algorithm).** Dropout is normally switched off when a network predicts. MC Dropout keeps it on and sends each window through the trained softmax network //T// = 30 times, each time with a different random set of units removed [3]. The prediction is the class with the largest mean probability, and the uncertainty is the entropy of that mean:", { spacing: { after: 40 } }),
  eqMC,
  p("The entropy //H//(//p̄//) is high when the averaged prediction is spread over the classes. The mutual information MI measures only how much the 30 passes disagree with each other. MC Dropout needs no training of its own: it reuses the weights of the softmax network."),
  p("**Evidential deep learning (Robert’s algorithm).** The network outputs a non-negative amount of evidence //e//__k__ for each class in place of probabilities. The evidence defines a Dirichlet distribution over the class probabilities [4]:", { spacing: { after: 40 } }),
  eqEDL,
  p("The vacuity //u// is 1 when the network has no evidence for any class and falls toward 0 as evidence grows; one forward pass gives both the prediction and its uncertainty. The loss is the expected cross-entropy under the Dirichlet plus a Kullback-Leibler term that pulls the evidence for the wrong classes toward zero; the weight of that term rises over the first 10 epochs. The squared-error loss of [4] did not train on our data, so we use the cross-entropy form from the same paper."),
  caption("**Table 1.** The four methods.", { keepNext: true }),
  table(
    [2000, 1300, 3060, 3000],
    [
      ["Method", "Course status", "How it predicts", "Uncertainty score //u//(//x//)"],
      ["Logistic regression", "taught in class", "linear model on 102 features", "1 − highest class probability"],
      ["Softmax network", "taught in class", "CNN with softmax output", "1 − highest class probability"],
      ["MC Dropout (Sirena)", "new", "mean of 30 passes with dropout on", "entropy of the mean prediction"],
      ["EDL (Robert)", "new", "CNN outputs Dirichlet evidence", "vacuity: classes ÷ total evidence"],
    ],
  ),
  p("**Three training setups.** //Plain//: the models see the four known exercises only. //Taught//: they also see background windows with the target “be uncertain here”. For the softmax network this is the cross-entropy between the uniform distribution and the prediction (outlier exposure [5]); for EDL it is the Kullback-Leibler term applied to all four outputs, which is zero when the network gives no evidence. MC Dropout runs on the taught softmax network; logistic regression has no taught version. //Other class//: the softmax network gets the same background windows as a fifth class, a reference in which rejection is ordinary classification. In every setup a window is rejected by Eq. (1).", { spacing: { before: 110, after: 90 } }),
];

const data = [
  h1("5. Data Description and Experimental Setup"),
  h2("Dataset and exploratory analysis"),
  p("RecoFit [1] is published by Microsoft Research (github.com/microsoft/Exercise-Recognition-from-Wearable-Sensors). It holds recordings from a sensor band on the forearm of 94 people during 126 gym visits. Each sample is a record of three-axis acceleration (g) and three-axis angular rate (°/s) at 50 Hz, with a person, a recording and a label (an exercise, or the non-exercise time between sets). We cut the recordings into 2 s windows (100 samples) with a 1 s step and keep the windows in which one label covers at least 80%. An exercise is eligible if at least 25 people did it and it has at least 10 minutes of data: 38 exercises (Figure 2) with 84,007 windows, next to 116,305 non-exercise windows. Looking at the data before designing the experiment changed four things:"),
  figure("fig_class_sizes.png", 6.5),
  caption("**Figure 2.** Minutes of data for each of the 38 eligible RecoFit exercises; the number at the end of a bar is the number of people.", { alignment: AlignmentType.CENTER }),
  bullet("**The dataset’s two files contain the same exercise data.** Used together, every exercise sample is counted twice. We take exercise windows from one file only."),
  bullet("**Class sizes are uneven**: 11 to 150 minutes and 25 to 61 people per exercise, and jumping jacks, one of our known exercises, is the smallest. We therefore weight the classes in the loss and report class-averaged scores."),
  bullet("**Each person did only part of the exercise list.** The participants form four groups with their own lists, and 76 of the 94 did one group’s list only. Folds are therefore balanced by exercise, so that every known exercise has at least three validation and five test people in every fold."),
  bullet("**Some exercises appear under two labels** (for example “Bicep Curl” and the two-arm dumbbell curl). Such twins stay on the same side of every split, and the two variants of our known exercises are counted neither as known nor as unknown."),
  p("The known exercises differ visibly in the raw signal: jumping jacks reach 3.9 g, the other three stay below 1.7 g, and the shoulder press varies least (standard deviation 0.11 to 0.18 g per axis). Of the 32 remaining exercises, 16 are //background// (available in training for the taught and Other-class models) and 16 are //held out// as the unknown test set; this division is drawn three times."),
  p("**Raw and processed data.** Both are too large to submit: the raw data are two MATLAB files of about 3.0 GB from the repository above, and the processed samples, windows and splits take about 2.1 GB. The submitted code downloads the raw files and rebuilds everything (scripts/prepare_data.py; see the README). Our own recordings are small and included with the code."),
  h2("Experimental setup"),
  beside(
    [
      p("We use five folds by person (about 63 training, 12 validation and 19 test people; nobody is in two parts) and the three background divisions: 15 runs per result, with one random seed. A run has about 3,800 known training windows and tests on about 1,100 known, 8,100 to 10,900 unknown-exercise and 19,700 to 26,300 non-exercise windows. The networks are trained with AdamW (learning rate 0.001, batch size 256, up to 60 epochs, early stopping) and a class-weighted loss. Taught and Other-class models receive 8,000 background-exercise and 4,000 non-exercise windows per run. A plain model keeps the epoch with the best validation score on the known classes; a taught model the epoch with the best validation score that also counts rejected background windows. All 120 runs took about 50 minutes on a laptop CPU."),
    ],
    [figure("wearable_axes.jpg", 2.0), caption("**Figure 3.** Our wearable with its sensor axes.")],
    2.15,
  ),
  p("**Our wearable** (Figure 3) is a Seeed XIAO ESP32-S3 microcontroller with a BMI160 six-axis sensor and a battery in a 3D-printed case; our firmware streams 50 Hz samples over Bluetooth Low Energy. On December 1 each of us recorded a 20-minute protocol with it: three sets of each known exercise, rest (standing and walking), two movements to be taught as background (arm circles, shadow boxing), two unknown movements never trained on (waving, torso twists) and, in Robert’s session, curls with the kit worn differently. Robert wore the kit on the left wrist and Sirena on the right. To adapt a RecoFit model to these recordings we freeze its convolution layers, re-fit the input normalization and retrain the two output layers; the result is tested on whole sets held out from training, in three rounds."),
];

const results = [
  h1("6. Experimental Results and Analyses"),
  p("**All methods recognize the known exercises equally well.** On people they have never seen, every model names about 96% of the known windows correctly (Table 2). They differ in what they do with everything else."),
  p("**Plain models accept most unknown movement, whichever score is used.** They accept 60 to 65% of the windows of the 16 unseen exercises and 54 to 74% of non-exercise windows. The reason is that a classifier with four outputs divides the whole input space among its four classes. Training only teaches it where the borders between the four lie; away from the training data it extrapolates with confidence. For 26 of the 32 other exercises, the plain softmax network calls more than half of the windows “lateral raise”. Every score inherits this. Softmax confidence is high, the dropout passes agree with each other, and the evidential network reports plenty of evidence, because nothing in training ever asked it for less."),
  p("**Teaching the models to be uncertain cuts this to 5 to 6%** (Table 2, Figure 4), and to 2 to 3% for non-exercise windows, at the same known accuracy. The taught softmax and EDL models accepted fewer unknown windows than their plain versions in every one of the 15 runs, and the AUROC rises from about 0.78 to 0.97. The three taught scores are close; EDL’s vacuity is the steadiest across runs (standard deviation 1.8 points against 3.8)."),
  caption("**Table 2.** Results on RecoFit test people: mean of 15 runs (± standard deviation for the headline column). “Accepted” columns should be low.", { keepNext: true }),
  table(
    [1050, 2800, 1000, 850, 1500, 1260, 900],
    [
      ["Setup", "Method (score)", "Known accuracy", "Known kept", "Unknown exercises accepted", "Non-exercise accepted", "AUROC"],
      ["Plain", "Logistic regression (1 − max //p//)", "0.957", "92%", "60 ± 12%", "54%", "0.80"],
      ["Plain", "Softmax (1 − max //p//)", "0.955", "93%", "65 ± 14%", "74%", "0.76"],
      ["Plain", "MC Dropout (entropy)", "0.955", "93%", "63 ± 15%", "73%", "0.77"],
      ["Plain", "EDL (vacuity)", "0.961", "93%", "63 ± 14%", "67%", "0.79"],
      ["Taught", "Softmax (1 − max //p//)", "0.962", "88%", "6.3 ± 3.8%", "2.9%", "0.97"],
      ["Taught", "MC Dropout (entropy)", "0.962", "88%", "6.1 ± 3.7%", "2.7%", "0.97"],
      ["Taught", "EDL (vacuity)", "0.956", "89%", "5.2 ± 1.8%", "2.1%", "0.97"],
      ["Other class", "Softmax (1 − max known //p//)", "0.958", "90%", "5.1 ± 2.6%", "2.6%", "0.97"],
    ],
    ["l", "l", "r", "r", "r", "r", "r"],
  ),
  new Paragraph({ spacing: { after: 60 }, children: [] }),
  beside(
    [
      p("**The taught models match an explicit “Other” class** (5.1%); the differences are inside the run-to-run spread. An uncertainty score can do the work of a reject class, but only after the model has been shown what to be uncertain about."),
      p("**Not every score survives teaching.** MC Dropout’s mutual information accepts 77% of unknown windows on the plain network and 97% on the taught one (AUROC 0.34). The taught network gives the same flat answer in every dropout pass, so the disagreement that mutual information measures is near zero for exactly the windows that should be rejected. The entropy of the mean carries the information instead, which is why Table 2 uses it."),
    ],
    [figure("fig_unknown_accepted.png", 3.0), caption("**Figure 4.** Unknown-exercise windows accepted, plain against taught (mean ± standard deviation over 15 runs). Logistic regression has no taught version.")],
    3.1,
  ),
  p("**The price is some known windows.** The threshold keeps 95% of the known windows of the validation people but only 88 to 89% of those of the test people for the taught models (92 to 93% for plain models): about one known window in ten is wrongly rejected, because people perform an exercise differently. A product would set the threshold on its wearer’s own data."),
  p("**More known classes make everything harder.** With 28 known exercises (one fold only), accuracy falls to 0.64 to 0.68 and the plain models accept 84 to 93% of unknown windows: many similar classes make the models less sure of the known windows, which loosens the threshold."),
  h2("On our own wearable"),
  p("Table 3 follows the taught EDL model, the one our application demonstrates, onto the wrist kit. Trained on RecoFit only, it hardly recognizes the lateral raise and accepts an arm at rest as an exercise. Fine-tuned on one wearer it works for that wearer but not for the other. With Sirena’s right-wrist recordings mirrored to the left wrist, the models fine-tuned on Robert name 86 to 99% of them correctly: the difference between us is mostly the wrist. The model trained on both of us recognizes the exercises of both but accepts more unknown movement, mostly torso twists in the right-wrist recording. Fine-tuning on Robert alone also made the model reject curls when the kit was rotated or its strap was loose (2% kept); training on both wearers restored the tolerance to a loose strap. These numbers come from two people and a few dozen training windows per exercise: they describe models personalised to two wearers, not a result across people. MC Dropout behaves similarly."),
  caption("**Table 3.** The taught EDL model on our wearable (held-out sets, mean of three rounds).", { keepNext: true }),
  table(
    [2500, 1700, 1150, 1050, 1350, 1610],
    [
      ["Model", "Tested on", "Known accuracy", "Known kept", "Unknown accepted", "Rest and taught accepted"],
      ["RecoFit only", "Robert", "0.80", "85%", "39%", "33%"],
      ["Fine-tuned on Robert", "Robert", "0.99", "95%", "3%", "1%"],
      ["Fine-tuned on Robert", "Sirena", "0.63", "25%", "0%", "7%"],
      ["Fine-tuned on both", "both", "0.99", "95%", "21%", "7%"],
    ],
    ["l", "l", "r", "r", "r", "r"],
  ),
  h2("Strengths, weaknesses and limits"),
  caption("**Table 4.** Strengths and weaknesses of each method.", { spacing: { before: 0, after: 100 }, keepNext: true }),
  table(
    [1800, 3700, 3860],
    [
      ["Method", "Strength", "Weakness"],
      ["Logistic regression", "fast, simple, as accurate as the networks", "no taught version; accepts most unknowns"],
      ["Softmax", "simple; rejects well once taught", "confident on unknown movement when plain"],
      ["MC Dropout", "no retraining; best calibrated with 28 classes", "30 passes; mutual information fails when taught"],
      ["EDL", "one pass; steadiest rejection when taught", "under-confident; training sensitive to its loss"],
    ],
  ),
  p("The results have limits. Each configuration was trained with one seed and we ran no significance tests; the spread is over folds and background divisions. The taught models saw non-exercise movement of other people in training, so only the unknown-exercise column measures movement never seen in any form. Rejection reaches as far as the background data does: the held-out exercises closest to a known one still pass most often (seated back fly, 35 to 37%). Finally, we changed the rule for choosing the epoch of a taught model after a first evaluation on the test people; the rule uses validation data only, but test results prompted the change.", { spacing: { before: 110, after: 90 } }),
];

const app = [
  h1("7. Application and User Interaction"),
  p("One command starts a local web page and the server that runs the models (Figure 5). **Input:** the user connects the wearable over Bluetooth or uploads a recorded file; the page shows the signal and how many samples arrive. **Output:** three models answer side by side once per second: the plain softmax network, taught MC Dropout and taught EDL, all fine-tuned on our recordings. **Explanation:** each card shows the model’s answer or “Unknown”, its probability for each exercise, its uncertainty on a 0 to 100% bar with the model’s limit marked and the measure named, and its answers of the last 30 seconds."),
  beside(
    [
      p("A second view puts one model to work. The taught EDL model, chosen because it accepted the fewest unknown windows and needs one pass, drives a repetition counter (the model our application demonstrates): a swing of the wrist counts as a repetition of an exercise only while the model accepts the movement as that exercise, and the count stands still while the model answers “Unknown”. A second page guides the recording of labelled sets (the recordings of Section 5). The interface was written with an AI assistant from our design decisions (Section 11); we tested it with the kit on."),
    ],
    [figure("app_page.png", 3.3), caption("**Figure 5.** The live page during a replay of our recording while the wearer stands still: the plain network answers “Lateral raise” with 97% probability, and the two taught models answer “Unknown”.")],
    3.4,
  ),
];

const conclusion = [
  h1("8. Conclusion"),
  p("We asked whether an uncertainty score lets a small exercise recognizer reject movement it was not trained on. On RecoFit, with unseen people and exercises, it does not: logistic regression, a softmax network, MC Dropout and EDL all recognize four known exercises with 0.96 accuracy and still accept 60 to 65% of unknown-exercise windows. Asking the model to be uncertain on other movement during training brings this to 5 to 6% at the same accuracy, level with an explicit “Other” class, at the price of a few more known windows rejected. We learned that an uncertainty score reflects what training asked of the model, that a score can stop working when the training changes (mutual information), and that a model trained on an armband needs a few minutes of the wearer’s own data to work on a wrist. Future work: more seeds and significance tests, more varied background data, a threshold per wearer, more wearers, and running the model on the device."),
];

const video = [
  h1("9. Video Demo"),
  p("==[Link to the 1 to 3 minute video: to be added]=="),
];

const references = [
  h1("10. References"),
  ...[
    "[1] D. Morris, T. S. Saponas, A. Guillory and I. Kelner. RecoFit: Using a Wearable Sensor to Find, Recognize, and Count Repetitive Exercises. CHI 2014, 3225–3234. doi:10.1145/2556288.2557116",
    "[2] D. Hendrycks and K. Gimpel. A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks. ICLR 2017. arXiv:1610.02136",
    "[3] Y. Gal and Z. Ghahramani. Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning. ICML 2016. arXiv:1506.02142",
    "[4] M. Sensoy, L. Kaplan and M. Kandemir. Evidential Deep Learning to Quantify Classification Uncertainty. NeurIPS 2018. arXiv:1806.01768",
    "[5] D. Hendrycks, M. Mazeika and T. Dietterich. Deep Anomaly Detection with Outlier Exposure. ICLR 2019. arXiv:1812.04606",
    "[6] Z. Huo, A. PakBin, X. Chen, N. Hurley, Y. Yuan, X. Qian, Z. Wang, S. Huang and B. Mortazavi. Uncertainty Quantification for Deep Context-Aware Mobile Activity Recognition and Unknown Context Discovery. AISTATS 2020. arXiv:2003.01753",
  ].map((t) => new Paragraph({ spacing: { after: 30 }, indent: { left: 300, hanging: 300 }, children: runs(t, { size: 20 }) })),
];

const contributions = [
  h1("11. Individual Contributions and Use of AI Tools"),
  p("**Robert Ashe.** Evidential deep learning (Robert’s algorithm for the course requirement), including the choice of its loss. The experimental design: the eligibility rule, the four known exercises, the three training setups and the headline measure. The data pipeline and splits, the softmax network and the training runs. The wearable kit and its firmware. The design and testing of the live application, a recording session, the fine-tuning experiments, the slides and the final version of this report."),
  p("**Sirena Rocca.** MC Dropout (Sirena’s algorithm for the course requirement)==: [the work done on it, to be completed by Sirena]==. ==Assembly of the second wearable kit; a recording session (right wrist); the pipeline diagram (Figure 1); the wearable slide and the simplification of the presentation; the first full draft of this report. [List drafted from the project record: Sirena to correct and complete.]=="),
  p("**AI tools.** We used Claude Code (Anthropic; Claude Opus 5.5 and Claude Fable 5.1 and 5.2) throughout, with the instructor’s permission. Under our direction it wrote most of the code: the data pipeline, the four models, the evaluation, the firmware, the web application and the fine-tuning scripts. It ran the experiments, produced the tables and generated figures, helped find and fix problems (the duplicated data, the epoch rule for taught models, the EDL loss), drafted the design documents and slides, checked our statements about papers [2] to [6] against their text, and drafted this report from our outline, our results and Sirena’s first draft, after which we reviewed and edited it. We chose the topic and the dataset, made the design decisions listed above, built the wearable, recorded the data, tested the application with the kit, and checked the results. The code includes a dated log of every AI contribution (docs/ai-use-log.md)."),
];

// ---- Document ----------------------------------------------------------------------------------
const doc = new Document({
  creator: "Robert Ashe and Sirena Rocca",
  title: "Uncertainty-Aware Activity Recognition",
  styles: { default: { document: { run: { font: FONT, size: BODY }, paragraph: { spacing: { line: 240 } } } } },
  numbering: { config: [{
    reference: "bullets",
    levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 220 } } } }],
  }] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: SMALL })] })] }) },
    children: [...title, ...intro, ...related, ...formulation, ...methods, ...data, ...results, ...app, ...conclusion, ...video, ...references, ...contributions],
  }],
});

const out = path.join(__dirname, "..", "final_report.docx");
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("wrote", out, buf.length, "bytes"); });
