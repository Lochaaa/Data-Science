/* The fact check from audit.py, moved to the browser. Same rules and the same regular expressions,
   for sentences that cite no source. The app also checks which source each sentence cites. */
{
const FACTS = {
  return_1d_pct: 0.13, return_5d_pct: -1.25, return_20d_pct: -11.01, return_120d_pct: -5.64,
  rsi_14: 30.8, last_close: 1230.4, sma_50: 1285.61, sma_200: 1306.73, drawdown_from_1y_high_pct: -22.37,
  above_sma_50: false, above_sma_200: false, golden_cross: false,
};
const MONTHS = "jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?";
const NOT_A_CLAIM = new RegExp(
  "\\b\\d+(?:(?:\\s*(?:-|to|and|or|,)\\s*)+\\d+)*[\\s-]*(?:trading[\\s-])?(?:day|week|month|year|session|hour|minute)s?\\b" +
  "|(?<![\\d.,])\\d+[dwy]\\b" +
  `|\\b\\d{1,2}\\s+(?:${MONTHS})\\b|\\b(?:${MONTHS})\\s+\\d{1,2}\\b(?![.%])` +
  "|\\b\\d{4}-\\d\\d-\\d\\d\\b|\\bNifty\\s?(?:Next\\s?)?\\d+\\b" +
  "|\\bFY\\s?'?\\d+|\\b(?:19|20)\\d\\d\\b(?!\\s*%)|\\bH-?1B\\b|\\bRSI\\s*\\(?14\\)?", "gi");
const NUM = /(?<![\w.])([-+−–]?)\s?(?:₹|\$|€|Rs\.?\s?)?(\d[\d,]*(?:\.\d+)?)(\s*(?:%|per\s?cent\b|pc\b|pct\b))?(?![\w]*_)/gi;
const DOWN = /fall|fell|drop|declin|down|loss|lost|losing|negative|below|drawdown|underperform|lower|slid|slump|weak|bearish|correct|decreas|lag|trail|behind|plung|pullback|off its|from its (?:1-year |52-week )?(?:high|peak)/i;
const SIDE = /\b(above|below)\b((?:(?!\babove\b|\bbelow\b)[^.;]){0,70}?(?:moving averages?|\bSMAs?\b|\bDMAs?\b))/gi;
const IF = /\b(?:if|unless|until|not|break\w*|mov(?:e|es|ing)|climb\w*|clos(?:e|es|ing)|rise\w*|return to|back|sustained|crossing|crosses|should|would|were)\b[^.;]{0,30}$/i;
const NO_CROSS = /\b(?:no|not|lack\w*|absen\w*|without|missing|never|yet to)\b[^.;]{0,40}$/i;
const RSI_HEDGE = /\b(?:not|n't|neither|nor|never|no longer|without|near\w*|close to|closer|approach\w*|toward\w*|neutral|moderate\w*|slightly|into|from|below|above|if|unless|until|when|historically|incorrect\w*)\b[^.;]{0,60}$/i;
const QUOTED = /\b(?:thesis|analyst)\b.{0,40}\b(?:mention|cite|claim|suggest|state|interpret|rel(?:y|ies)|use)/i;
const LEVELS = new Set([20, 30, 40, 50, 60, 70, 80]);

/* every measurement on the board: [value, is it a percentage] */
const BOARD = Object.entries(FACTS).flatMap(([k, v]) =>
  typeof v === "boolean" ? [] : k.endsWith("_pct") ? [[v, true]] : k === "rsi_14" ? [[v, false], [v, true]] : [[v, false]]);

function check(text) {
  const issues = [], seen = { numbers: 0, trends: 0 };
  for (const [, sign, raw, pc] of text.replace(NOT_A_CLAIM, " ").matchAll(NUM)) {
    const digits = raw.replace(/,+$/, "").replaceAll(",", ""), value = +digits, dec = (digits.split(".")[1] || "").length, pct = !!pc;
    if (LEVELS.has(value) && !pct && /\bRSI\b|relative strength/i.test(text)) continue;
    seen.numbers++;
    const shown = value.toFixed(dec) + (pct ? "%" : ""), minus = sign && "-−–".includes(sign);
    const hit = BOARD.find(([v, p]) => p === pct && Math.abs(Math.abs(v) - value) <= 0.5 * 10 ** -dec + 1e-9);
    if (!hit) issues.push({ kind: "wrong_number", mark: raw.replace(/,+$/, "") + (pc || ""), says: `${shown} is not on the board.` });
    else if (hit[0] < 0 && pct && !minus && !DOWN.test(text)) issues.push({ kind: "lost_sign", mark: raw.replace(/,+$/, "") + (pc || ""), says: `${shown} lost its minus sign. The real figure is −${Math.abs(hit[0])}%.` });
  }
  for (const m of text.matchAll(SIDE)) {
    if (IF.test(text.slice(0, m.index))) continue;
    for (const days of m[2].match(/\b(50|200)\b/g) || []) {
      seen.trends++;
      if (FACTS["above_sma_" + days] !== (m[1].toLowerCase() === "above")) issues.push({ kind: "wrong_trend", mark: m[0], says: `The price is below its ${days}-day average, not above it.` });
    }
  }
  for (const m of text.matchAll(/golden cross(?!\s*(?:is|=|:)?\s*false)/gi)) {
    const before = text.slice(0, m.index);
    if (/\b(?:if|until|unless|potential|possible|would|await\w*)\b[^.;]{0,30}$/i.test(before)) continue;
    seen.trends++;
    if (!NO_CROSS.test(before)) issues.push({ kind: "wrong_trend", mark: m[0], says: "There is no golden cross. The 50-day average is below the 200-day one." });
  }
  for (const sentence of text.split(/(?<=[.;])\s/)) {
    if (QUOTED.test(sentence)) continue;
    for (const m of sentence.matchAll(/\bover(sold|bought)\b/gi)) {
      if (RSI_HEDGE.test(sentence.slice(0, m.index))) continue;
      seen.trends++;
      const sold = m[1].toLowerCase() === "sold";
      if (sold ? FACTS.rsi_14 >= 31 : FACTS.rsi_14 <= 69) issues.push({ kind: "wrong_trend", mark: m[0], says: `The RSI is ${FACTS.rsi_14}. ${sold ? "Oversold means below 30." : "Overbought means above 70."}` });
    }
  }
  return { issues, seen };
}
globalThis.factCheck = check;
}
