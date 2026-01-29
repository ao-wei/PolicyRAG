const assert = require("node:assert");

function appendDelta(content, chunk) {
  if (!chunk) return content;
  if (content && chunk.startsWith(content)) {
    return chunk;
  }
  if (content.endsWith(chunk)) {
    return content;
  }
  return content + chunk;
}

function main() {
  let content = "";
  content = appendDelta(content, "结论");
  content = appendDelta(content, "结论: 学业");
  content = appendDelta(content, "学业");
  assert.equal(content, "结论: 学业");
  console.log("ok: chat delta dedupe");
}

main();
