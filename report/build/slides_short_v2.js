// Builds report/slides_short_v2.pptx: the simplified short deck (title, five content slides, a
// closing slide with the demo link). Same style as report/build/slides.js, with less on each
// slide. It never writes report/slides_short.pptx, which was edited by hand in PowerPoint.
//   NODE_PATH=<folder with node_modules> node report/build/slides_short_v2.js <path to apply_theme.js>
// Numbers: means over the 15 runs in reports/runs (share of windows accepted at the limit, and
// accuracy on the four known exercises), as in reports/tables/scores_by_protocol.md.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const THEME = {
  name: "UAAR",
  headFontFace: "Bahnschrift",
  bodyFontFace: "Segoe UI",
  colors: {
    dk1: "0B0B0B", lt1: "FCFCFB", dk2: "52514E", lt2: "F9F9F7",
    accent1: "D03B3B", accent2: "2A78D6", accent3: "EB6834", accent4: "1BAF7A", accent5: "EDA100",
    accent6: "898781", hlink: "0B0B0B", folHlink: "52514E",
  },
};
const HAIR = "E1E0D9"; // hairline: not a scheme colour
const GREY = "B9B7B0";
const HEAD = "Bahnschrift";

// Non-exercise windows (rest, walking, non-exercise) accepted at the limit, of every 100.
const NONEX = { softmax: [74, 3], mcdropout: [73, 3], edl: [67, 2] }; // [plain, taught]

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.title = "How to make AI less of a know-it-all";
pres.author = "Robert Ashe and Sirena Rocca";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const INK = C.text1, INK2 = C.text2, SURFACE = C.background1, PAGE = C.background2;
const RED = C.accent1, MUTED = C.accent6;
const CLASS = { "Jumping jacks": C.accent2, "Lateral raise": C.accent3, "Shoulder press": C.accent4, Curl: C.accent5 };

pres.defineSlideMaster({ title: "Title", background: { color: PAGE }, objects: [] });
pres.defineSlideMaster({
  title: "Content",
  background: { color: PAGE },
  objects: [
    { text: { text: "", options: { shape: pres.ShapeType.ellipse, x: 0.6, y: 0.5, w: 0.62, h: 0.62, fill: { color: INK }, line: { color: INK } } } },
    { placeholder: { options: { name: "title", type: "title", x: 1.45, y: 0.38, w: 11.2, h: 0.86, fontFace: HEAD, fontSize: 30, bold: true, color: INK, align: "left", valign: "middle", margin: 0 }, text: "Slide title" } },
    { text: { text: "Uncertainty-aware activity recognition", options: { x: 0.6, y: 7.0, w: 6, h: 0.3, fontSize: 10, color: MUTED, margin: 0 } } },
  ],
  slideNumber: { x: 0.6, y: 0.5, w: 0.62, h: 0.62, fontFace: HEAD, fontSize: 20, bold: true, color: SURFACE, align: "center", valign: "middle" },
});

// ---- shared pieces ---------------------------------------------------------------------------------
let n = 0;
const name = (what) => `${what} ${++n}`;
function text(slide, str, o) {
  slide.addText(str, { isTextBox: true, margin: 0, color: INK, fontSize: 14, valign: "top", objectName: name("Text"), ...o });
}
/** A card; `chosen` draws the heavy ink outline that marks our approach. */
function card(slide, x, y, w, h, { chosen = false } = {}) {
  slide.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.06, fill: { color: SURFACE }, line: chosen ? { color: INK, width: 3 } : { color: HAIR, width: 1 }, objectName: name(chosen ? "Chosen card" : "Card") });
}
function pill(slide, str, x, y, w, { dark = false, h = 0.5, fontSize = 15 } = {}) {
  slide.addText(str, {
    shape: pres.ShapeType.roundRect, rectRadius: h / 2, x, y, w, h, isTextBox: true, margin: 0,
    fill: { color: dark ? INK : SURFACE }, line: { color: INK, width: 1.5 },
    color: dark ? SURFACE : INK, fontFace: HEAD, fontSize, align: "center", valign: "middle", objectName: name("Pill"),
  });
}
function chip(slide, x, y, size, color) {
  slide.addShape(pres.ShapeType.roundRect, { x, y, w: size, h: size, rectRadius: 0.03, fill: { color }, line: { color }, objectName: name("Chip") });
}
function content(title, notes) {
  const slide = pres.addSlide({ masterName: "Content" });
  slide.addText(title, { placeholder: "title" });
  slide.addNotes(notes);
  return slide;
}

// ---- 1 Title --------------------------------------------------------------------------------------
function slideTitle() {
  const s = pres.addSlide({ masterName: "Title" });
  s.addNotes("About 20 seconds. Picture someone who forgot to take off their activity tracker and went out to lunch. They pick up a burger. To a sensor on the wrist, lifting a burger to your mouth looks a lot like a curl. A standard model says curl, and it is sure of it (the 90 percent is an illustration). The model we want says: I don't know this movement. Getting from the first answer to the second is our project.");
  text(s, "How to make AI less\nof a know-it-all", { x: 0.7, y: 1.5, w: 6.7, h: 1.6, fontFace: HEAD, fontSize: 44, bold: true });
  text(s, "Uncertainty-aware activity recognition on a custom built wearable IMU", { x: 0.7, y: 3.4, w: 5.9, h: 0.9, fontSize: 20, color: INK2 });
  text(s, "Robert Ashe and Sirena Rocca", { x: 0.7, y: 5.3, w: 6, h: 0.4, fontSize: 18, bold: true });
  text(s, "CompE 510, December 3, 2026", { x: 0.7, y: 5.75, w: 6, h: 0.35, fontSize: 14, color: INK2 });

  // The scene: an activity tracker left on at lunch, then what each model says about the burger.
  const X = 7.3, W = 5.4, D = 0.85;
  const icon = (file, x, dark, alt) => {
    s.addShape(pres.ShapeType.ellipse, { x, y: 1.5, w: D, h: D, fill: { color: dark ? INK : SURFACE }, line: { color: INK, width: 1.5 }, objectName: name("Icon circle") });
    s.addImage({ path: path.join(__dirname, "..", "assets", file), x: x + 0.19, y: 1.69, w: D - 0.38, h: D - 0.38, altText: alt, objectName: `Icon: ${alt}` });
  };
  icon("icon_tracker.png", X, true, "an activity tracker");
  icon("icon_burger.png", X + D + 0.15, false, "a burger");
  text(s, [
    { text: "Tracker left on at lunch.", options: { bold: true, fontSize: 16, breakLine: true } },
    { text: "Every bite of burger looks like a curl.", options: { color: INK2 } },
  ], { x: X + 2 * D + 0.4, y: 1.5, w: W - 2 * D - 0.1, h: D, fontSize: 14, valign: "middle" });
  const bubble = (y, h, saying, dark, who, verdict, color) => {
    s.addShape(pres.ShapeType.wedgeRoundRectCallout, { x: X, y, w: W, h, fill: { color: dark ? INK : SURFACE }, line: { color: INK, width: 1.5 }, objectName: name("Speech bubble") });
    text(s, saying, { x: X + 0.35, y, w: W - 0.7, h, fontFace: HEAD, fontSize: 24, bold: true, color: dark ? SURFACE : INK, valign: "middle" });
    text(s, [{ text: `${who}:  `, options: { color: INK2 } }, { text: verdict, options: { bold: true, color } }], { x: X + 1.95, y: y + h + 0.1, w: W - 1.65, h: 0.32, fontSize: 13, valign: "middle" });
  };
  bubble(2.75, 1.0, "\u201CCurl. I\u2019m 90% sure.\u201D", false, "Standard model", "confidently wrong", RED);
  bubble(4.5, 1.0, "\u201CI don\u2019t know this movement.\u201D", true, "Uncertainty-aware model", "knows its limits", INK);
}

// ---- 2 The problem and the task -------------------------------------------------------------------
function slideProblem() {
  const s = content("The problem: a standard model always gives an answer",
    "About 45 seconds. A standard classifier has to pick one of its classes, whatever it is shown. Here is what that means for a model trained on four exercises. On those four exercises it is 96 percent accurate. But show it movement that is not one of them, like resting or walking, and 74 percent of the time it still names one of its four exercises, with confidence. It is not unsure; it is confidently wrong. So our task, on the right: given two-second windows of wrist IMU data, label each window as one of the four known exercises, or as unknown. The data is RecoFit.");
  text(s, "A standard classifier must always pick one of its classes, even for movement it was never trained on.", { x: 0.6, y: 1.65, w: 6.0, h: 0.75, fontSize: 17 });
  const stat = (y, big, color, small) => {
    text(s, big, { x: 0.6, y, w: 2.75, h: 1.2, fontFace: HEAD, fontSize: 72, bold: true, color, valign: "middle" });
    text(s, small, { x: 3.1, y, w: 3.9, h: 1.2, fontSize: 17, valign: "middle" });
  };
  stat(2.85, "96%", INK, "correct on the four exercises\nit was trained on");
  stat(4.3, "74%", RED, [{ text: "confidently wrong", options: { bold: true, color: RED, breakLine: true } }, { text: "on non-exercise movement,", options: { breakLine: true } }, { text: "such as resting or walking" }]);

  card(s, 7.3, 1.6, 5.45, 4.2);
  text(s, "The task", { x: 7.6, y: 1.8, w: 4.9, h: 0.42, fontFace: HEAD, fontSize: 22, bold: true });
  const rows = [
    ["Given", "2-second windows of wrist IMU data, labelled with four exercises"],
    ["Goal", "label each window as one of the four exercises, or as \"unknown\""],
  ];
  rows.forEach(([head, body], i) => {
    const y = 2.5 + i * 0.85;
    text(s, head, { x: 7.6, y, w: 1.0, h: 0.6, fontFace: HEAD, fontSize: 17, bold: true });
    text(s, body, { x: 8.6, y, w: 3.9, h: 0.7, fontSize: 15 });
  });
  ["Curl", "Shoulder press", "Lateral raise", "Jumping jacks"].forEach((label, i) => {
    const x = 7.6 + (i % 2) * 1.75, y = 4.3 + Math.floor(i / 2) * 0.42;
    chip(s, x, y + 0.06, 0.22, CLASS[label]);
    text(s, label, { x: x + 0.32, y, w: 1.4, h: 0.34, fontSize: 13, valign: "middle" });
  });
  text(s, "or", { x: 11.0, y: 4.51, w: 0.35, h: 0.34, fontSize: 13, color: INK2, align: "center", valign: "middle" });
  pill(s, "Unknown", 11.4, 4.48, 1.1, { h: 0.4, fontSize: 13 });
  text(s, "Data: RecoFit (Morris et al. 2014)", { x: 7.6, y: 5.32, w: 4.9, h: 0.26, fontSize: 11, color: INK2 });
}

// ---- 3 The models we trained ----------------------------------------------------------------------
function slideModels() {
  const s = content("Four ways to measure uncertainty",
    "About 40 seconds. Four models, each with its own way of measuring uncertainty. Logistic regression and the softmax network are from class; for both, uncertainty is one minus the highest class probability. MC Dropout, which Sirena implemented, runs the network thirty times with dropout left on and looks at how spread out the answers are. The evidential network, which Robert implemented, outputs evidence for each class; little evidence in total means high uncertainty, and it needs one pass. Along the bottom is how we trained and tested: five folds by person, so test people are never seen in training; sixteen exercises held out as unknown; sixteen other exercises and rest used as other movement in training, which the next slide explains; fifteen runs behind every number.");
  const methods = [
    ["Taught in class", "Logistic regression", "A linear model on 102 handcrafted features of the window.", "", "Least confidence", "1 − highest class probability"],
    ["Taught in class", "Softmax network", "A small 1-D convolutional network with a softmax output.", "", "Least confidence", "1 − highest class probability"],
    ["New: Sirena", "MC Dropout", "The same network run 30 times with dropout left on.", "Gal and Ghahramani 2016", "Predictive entropy", "entropy of the average of the 30 passes"],
    ["New: Robert", "Evidential network", "The network outputs evidence for each class, in one pass.", "Sensoy et al. 2018", "Vacuity", "number of classes ÷ total evidence"],
  ];
  methods.forEach(([tag, title, how, cite, measure, formula], i) => {
    const x = 0.6 + i * 3.08;
    const isNew = tag.startsWith("New");
    card(s, x, 1.55, 2.9, 4.05);
    pill(s, tag, x + 0.25, 1.75, isNew ? 1.5 : 1.75, { dark: isNew, h: 0.36, fontSize: 12 });
    text(s, title, { x: x + 0.25, y: 2.25, w: 2.45, h: 0.8, fontFace: HEAD, fontSize: 22, bold: true });
    text(s, how, { x: x + 0.25, y: 3.05, w: 2.45, h: 0.75, fontSize: 14, color: INK2 });
    if (cite) text(s, cite, { x: x + 0.25, y: 3.86, w: 2.45, h: 0.24, fontSize: 11, color: MUTED });
    text(s, "Uncertainty", { x: x + 0.25, y: 4.2, w: 2.45, h: 0.26, fontSize: 12, color: INK2 });
    text(s, measure, { x: x + 0.25, y: 4.46, w: 2.45, h: 0.36, fontFace: HEAD, fontSize: 17, bold: true });
    text(s, formula, { x: x + 0.25, y: 4.84, w: 2.45, h: 0.56, fontSize: 14 });
  });
  const facts = [["5 folds", "by person; test people are never seen"], ["16 exercises", "held out as unknown, never seen in any form"], ["16 others + rest", "used as the other movement in training"], ["15 runs", "behind every number"]];
  facts.forEach(([big, small], i) => {
    const x = 0.6 + i * 3.08;
    text(s, big, { x, y: 5.9, w: 2.9, h: 0.38, fontFace: HEAD, fontSize: 18, bold: true });
    text(s, small, { x, y: 6.28, w: 2.9, h: 0.45, fontSize: 12, color: INK2 });
  });
}

// ---- 4 Three ways to train ------------------------------------------------------------------------
function slideTraining() {
  const s = content("Three ways to train: plain, an \"Other\" class, and taught",
    "About 45 seconds. We train in three ways. The bars show what each typically does with a movement it does not know. Plain: trained on the four exercises only, so it names one of them and is confident, and wrong. A common fix is a fifth class called Other: it works, but the model just classifies; it has no notion of being unsure. Our approach is on the right, taught: we show the model the same other movement and tell it to be uncertain there. It keeps its four outputs, spreads its answer evenly, and the uncertainty score says unknown. This is the idea of outlier exposure, from Hendrycks and others.");
  const setups = [
    ["Plain", "Trained on the four exercises only.", "", [["Lateral raise", 0.9, CLASS["Lateral raise"]], ["Curl", 0.05, CLASS.Curl], ["Shoulder press", 0.03, CLASS["Shoulder press"]], ["Jumping jacks", 0.02, CLASS["Jumping jacks"]]], "Confident, and wrong", RED, false],
    ["\"Other\" class", "Other movement as a fifth class. Reference only.", "", [["Other", 0.95, GREY], ["Lateral raise", 0.02, CLASS["Lateral raise"]], ["Curl", 0.01, CLASS.Curl], ["Shoulder press", 0.01, CLASS["Shoulder press"]]], "Classified, not uncertain", INK, false],
    ["Taught", "Also shown other movement, with the target \"be uncertain here\".", "Outlier exposure, Hendrycks et al. 2019", [["Lateral raise", 0.26, CLASS["Lateral raise"]], ["Curl", 0.25, CLASS.Curl], ["Shoulder press", 0.25, CLASS["Shoulder press"]], ["Jumping jacks", 0.24, CLASS["Jumping jacks"]]], "Unsure, so it answers unknown", INK, true],
  ];
  setups.forEach(([title, how, cite, bars, verdict, color, chosen], i) => {
    const x = 0.6 + i * 4.11;
    card(s, x, 1.6, 3.9, 4.3, { chosen });
    text(s, title, { x: x + 0.3, y: 1.8, w: 2.0, h: 0.45, fontFace: HEAD, fontSize: 22, bold: true });
    if (chosen) pill(s, "Our approach", x + 2.15, 1.83, 1.45, { dark: true, h: 0.36, fontSize: 12 });
    text(s, how, { x: x + 0.3, y: 2.3, w: 3.3, h: 0.55, fontSize: 14, color: INK2 });
    if (cite) text(s, cite, { x: x + 0.3, y: 2.88, w: 3.3, h: 0.24, fontSize: 11, color: MUTED });
    bars.forEach(([label, v, barColor], j) => {
      const y = 3.35 + j * 0.39;
      text(s, label, { x: x + 0.3, y, w: 1.45, h: 0.28, fontSize: 12, valign: "middle" });
      s.addShape(pres.ShapeType.roundRect, { x: x + 1.8, y: y + 0.04, w: Math.max(0.05, 1.3 * v), h: 0.2, rectRadius: 0.03, fill: { color: barColor }, line: { color: barColor }, objectName: name("Bar") });
      text(s, `${Math.round(100 * v)}%`, { x: x + 1.8 + Math.max(0.05, 1.3 * v) + 0.08, y, w: 0.6, h: 0.28, fontSize: 12, color: INK2, valign: "middle" });
    });
    text(s, verdict, { x: x + 0.3, y: 5.15, w: 3.4, h: 0.45, fontFace: HEAD, fontSize: 17, bold: true, color, valign: "middle" });
  });
  text(s, "Typical output for a movement the model does not know (illustration).", { x: 0.6, y: 6.1, w: 8, h: 0.3, fontSize: 12, color: INK2 });
}

// ---- 5 Result -------------------------------------------------------------------------------------
function slideResult() {
  const [plain, taught] = NONEX.softmax;
  const s = content("Result: taught models are rarely confidently wrong",
    `About 40 seconds. One question: out of 100 windows of non-exercise movement, resting or walking, how many does the model still name as one of its four exercises? Each dot is one window; red means confidently wrong. The plain softmax network: ${plain} out of 100. The same network, taught to be uncertain: ${taught} out of 100. The other two networks behave the same way: MC Dropout goes from ${NONEX.mcdropout[0]} to ${NONEX.mcdropout[1]}, the evidential network from ${NONEX.edl[0]} to ${NONEX.edl[1]}. And teaching costs nothing on the known exercises: accuracy stays at 96 percent. (If asked: on the sixteen exercises never seen in training, the softmax network goes from 65 to 6. Averages over fifteen runs, one seed.)`);
  text(s, "Out of 100 non-exercise movements (resting, walking), how many does the model name as an exercise?", { x: 0.6, y: 1.5, w: 12.1, h: 0.4, fontSize: 17 });
  const panel = (x, title, how, count, color, chosen) => {
    card(s, x, 2.15, 5.95, 3.75, { chosen });
    const pitch = 0.31, size = 0.23, gx = x + 0.35, gy = 2.15 + (3.75 - (9 * pitch + size)) / 2;
    for (let k = 0; k < 100; k++) {
      const wrong = k < count;
      s.addShape(pres.ShapeType.ellipse, { x: gx + (k % 10) * pitch, y: gy + Math.floor(k / 10) * pitch, w: size, h: size, fill: { color: wrong ? RED : HAIR }, line: { color: wrong ? RED : HAIR }, objectName: name(wrong ? "Wrong" : "Dot") });
    }
    const tx = x + 3.75;
    text(s, title, { x: tx, y: 2.45, w: 2.0, h: 0.42, fontFace: HEAD, fontSize: 24, bold: true });
    text(s, how, { x: tx, y: 2.9, w: 2.0, h: 0.5, fontSize: 12, color: INK2 });
    text(s, String(count), { x: tx, y: 3.5, w: 2.0, h: 1.25, fontFace: HEAD, fontSize: 88, bold: true, color, valign: "middle" });
    text(s, "of 100 are confidently wrong", { x: tx, y: 4.85, w: 2.0, h: 0.6, fontSize: 14 });
  };
  panel(0.6, "Plain", "softmax network, four exercises only", plain, RED, false);
  panel(6.8, "Taught", "the same network, taught to be uncertain", taught, INK, true);
  text(s, [
    { text: "The other networks agree:  ", options: { color: INK2 } },
    { text: `MC Dropout ${NONEX.mcdropout[0]} → ${NONEX.mcdropout[1]}`, options: { bold: true } },
    { text: "   Evidential network ", options: { bold: true } }, { text: `${NONEX.edl[0]} → ${NONEX.edl[1]}`, options: { bold: true } },
    { text: "      Accuracy on known exercises stays at 96%.", options: { color: INK2 } },
  ], { x: 0.6, y: 6.2, w: 12.15, h: 0.4, fontSize: 14, valign: "middle" });
}

// ---- 6 The wearable -------------------------------------------------------------------------------
function slideWearable() {
  const s = content("The wearable: a wrist IMU we built for this project",
    "About 25 seconds. This is the device the demo runs on. We built it: a small ESP32 board with an inertial sensor, a battery and a button in a printed case. The sensor measures acceleration and rotation on three axes each, fifty times a second, and the board sends the samples over Bluetooth to the laptop. (If asked: the models were trained on RecoFit, recorded with another device on the forearm, so making them work on this one was part of the project.)");
  const photo = (file, x, caption) => {
    const found = [".jpg", ".jpeg", ".png"].map((e) => path.join(__dirname, "..", "assets", file + e)).find((f) => fs.existsSync(f));
    const y = 2.0, w = 4.3, h = 3.225; // 4:3, the shape of the photos
    s.addImage({ path: found, x, y, w, h, altText: caption, objectName: `Photo: ${caption}` });
    s.addShape(pres.ShapeType.rect, { x, y, w, h, fill: { type: "none" }, line: { color: HAIR, width: 1 }, objectName: name("Frame") });
    text(s, caption, { x, y: y + h + 0.1, w, h: 0.3, fontSize: 12, color: INK2 });
  };
  photo("wearable_assembly", 0.6, "Inside the case: board, sensor, button and battery");
  photo("wearable_axes", 5.05, "Worn on the wrist, with the three sensor axes");
  const facts = [
    ["Sensor", "3-axis accelerometer and gyroscope, 50 samples per second"],
    ["Board", "XIAO ESP32-S3 with a small battery, running our own firmware"],
    ["Connection", "Bluetooth to the browser on the laptop"],
  ];
  facts.forEach(([head, body], i) => {
    const y = 2.05 + i * 1.15;
    text(s, head, { x: 9.7, y, w: 3.05, h: 0.4, fontFace: HEAD, fontSize: 20, bold: true, valign: "middle" });
    text(s, body, { x: 9.7, y: y + 0.42, w: 3.05, h: 0.6, fontSize: 14, color: INK2 });
  });
}

// ---- 7 The hand-over to the demo ------------------------------------------------------------------
function slideClosing() {
  const s = pres.addSlide({ masterName: "Title" });
  s.addNotes("Hand-over, about 15 seconds, then the demo. The app is one local web page; the wearable streams to it over Bluetooth. First the three models side by side: at rest the taught models should say unknown; a curl and a shoulder press, all three agree; then a movement none of them knows, and the plain network keeps naming an exercise while the other two say unknown. Then the second tab: the evidential network alone drives a rep counter, which stops counting when the model does not know the movement. If Bluetooth fails, start the page with the replay option and narrate the recording.");
  text(s, "Live demo", { x: 0.7, y: 1.2, w: 8, h: 1.1, fontFace: HEAD, fontSize: 50, bold: true });
  text(s, "One web page: the wearable uploads its stream, the models answer.", { x: 0.7, y: 2.35, w: 9, h: 0.5, fontSize: 20, color: INK2 });
  const steps = [
    ["1", "Compare the models", "rest, a curl, a shoulder press, then a movement no model was trained on"],
    ["2", "One model at work", "the evidential network counts repetitions, and stops while it answers unknown"],
  ];
  steps.forEach(([num, head, body], i) => {
    const y = 3.35 + i * 1.15;
    s.addText(num, { shape: pres.ShapeType.ellipse, x: 0.7, y: y + 0.04, w: 0.56, h: 0.56, isTextBox: true, margin: 0, fill: { color: INK }, line: { color: INK }, color: SURFACE, fontFace: HEAD, fontSize: 20, bold: true, align: "center", valign: "middle", objectName: name("Step") });
    text(s, head, { x: 1.5, y, w: 6.5, h: 0.5, fontFace: HEAD, fontSize: 24, bold: true, valign: "middle" });
    text(s, body, { x: 1.5, y: y + 0.52, w: 6.8, h: 0.45, fontSize: 15, color: INK2 });
  });
  s.addText([{ text: "Open the live demo", options: { hyperlink: { url: "http://localhost:8000/", tooltip: "The demo page (start it with: uv run scripts/demo.py)" } } }], {
    shape: pres.ShapeType.roundRect, rectRadius: 0.1, x: 8.6, y: 3.45, w: 4.1, h: 0.9, isTextBox: true, margin: 0,
    fill: { color: INK }, line: { color: INK }, color: SURFACE, fontFace: HEAD, fontSize: 26, bold: true, align: "center", valign: "middle", objectName: "Button: open the live demo",
  });
  text(s, "localhost:8000", { x: 8.6, y: 4.45, w: 4.1, h: 0.3, fontSize: 13, color: INK2, align: "center" });
}

slideTitle();
slideProblem();
slideModels();
slideTraining();
slideResult();
slideWearable();
slideClosing();

const out = path.join(__dirname, "..", "slides_short_v2.pptx");
pres.writeFile({ fileName: out }).then(async () => {
  const { applyTheme } = require(process.argv[2]);
  await applyTheme(out, THEME);
  console.log("wrote", out);
});
