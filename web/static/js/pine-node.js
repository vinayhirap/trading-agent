/* Runs a Pine script once, outside the browser, for the alert watcher.
   stdin: the job as JSON. stdout: what the script drew. argv[2]: the PineTS library file. */
"use strict";
const PineRun = require("./pine-run.js");
let input = "";
process.stdin.on("data", chunk => { input += chunk; });
process.stdin.on("end", async () => {
  const print = console.log;
  console.log = console.warn = () => {};          // the library's messages must not spoil the answer
  try {
    const job = JSON.parse(input), out = await PineRun.run(require(process.argv[2]), job);
    delete out.drawings;
    if (!job.keepTables) delete out.tables;
    print(JSON.stringify({ok: true, ...out}));
  } catch (err) {
    print(JSON.stringify({ok: false, error: String(err && err.message || err).slice(0, 300)}));
  }
});
