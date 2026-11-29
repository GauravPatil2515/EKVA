// Minimal progressive enhancement for the static landing page.
// No analytics, no external requests, no build step.
(function () {
  "use strict";

  document.querySelectorAll(".copy-button").forEach(function (button) {
    button.addEventListener("click", function () {
      var value = button.getAttribute("data-copy") || "";
      var original = button.textContent;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(value).then(function () {
          button.textContent = "Copied";
          window.setTimeout(function () { button.textContent = original; }, 1600);
        }).catch(function () {
          button.textContent = value;
        });
      } else {
        button.textContent = value;
      }
    });
  });

  // Keep deep links honest: if the evidence ledger is missing, say so instead
  // of silently navigating to a 404 on a fork.
  var ledger = document.querySelector('a[href="EVIDENCE.md"]');
  if (ledger) {
    ledger.title = "Evidence ledger: verified, analytical and pending claims";
  }
})();
