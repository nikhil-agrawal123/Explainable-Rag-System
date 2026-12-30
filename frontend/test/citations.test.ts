import assert from "node:assert/strict";
import test from "node:test";

import { citedIds, parseAnswer } from "../src/utils/citations.ts";

const cited = (answer: string) => citedIds(parseAnswer(answer));

test("finds the same citations as extract_citations in stage_6_scoring.py", () => {
  assert.deepEqual(cited("x [A_CH0]."), ["A_CH0"]);
  assert.deepEqual(cited("x [Ref: A_CH0; ref: B_CH1, C_CH2]."), ["A_CH0", "B_CH1", "C_CH2"]);
  assert.deepEqual(cited("**x [B_CH1]**\n* y [A_CH0] [B_CH1]"), ["B_CH1", "A_CH0"]);
  assert.deepEqual(cited("nothing [] here"), []);
});

test("keeps other text as it is, including HTML and unpaired asterisks", () => {
  const html = '<img src=x onerror="a()"> ';
  assert.deepEqual(parseAnswer(`- ${html}[A]`), [{ bullet: true, parts: [{ text: html, bold: false }, { ids: ["A"] }] }]);
  assert.deepEqual(parseAnswer("a **b**")[0]?.parts, [{ text: "a ", bold: false }, { text: "b", bold: true }]);
  assert.equal(parseAnswer("2 ** 3")[0]?.parts.map((part) => ("text" in part ? part.text : "")).join(""), "2 ** 3");
});
