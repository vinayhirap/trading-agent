/* Runs the person's Pine script off the page's main thread.
   PineTS (AGPL-3.0, github.com/LuxAlgo/PineTS) is fetched at a pinned version and checked against its hash. */
"use strict";
importScripts("/static/js/pine-run.js");
const LIBRARY = "https://cdn.jsdelivr.net/npm/pinets@0.13.1/dist/pinets.min.browser.js";
const HASH = "sha384-NzDA7G9jrNy5cAxhIc4y2cc1OLrhXj5+4DwrV4zQGJBVvXJ4OzLUXiME4MkDzQgI";

onmessage = async e => {
  try {
    if (!self.PineTSLib) {
      const reply = await fetch(LIBRARY, {integrity: HASH, credentials: "omit"});
      importScripts(URL.createObjectURL(new Blob([await reply.text()], {type: "text/javascript"})));
    }
    postMessage({ok: true, ...await PineRun.run(self.PineTSLib, e.data)});
  } catch (err) {
    postMessage({ok: false, error: String(err && err.message || err).slice(0, 300)});
  }
};
