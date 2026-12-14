// Sorting and filtering for the results tables. The page works without it.
(function () {
  "use strict";
  var tables = Array.prototype.slice.call(document.querySelectorAll("table.runs"));
  if (!tables.length) return;

  function cellValue(row, index) {
    var cell = row.children[index];
    if (!cell) return "";
    return cell.hasAttribute("data-v") ? cell.getAttribute("data-v") : cell.textContent.trim();
  }

  tables.forEach(function (table) {
    var headers = Array.prototype.slice.call(table.querySelectorAll("thead th"));
    headers.forEach(function (th, index) {
      var button = th.querySelector("button");
      if (!button) return;
      button.addEventListener("click", function () {
        var ascending = th.getAttribute("aria-sort") !== "ascending";
        headers.forEach(function (other) { other.removeAttribute("aria-sort"); });
        th.setAttribute("aria-sort", ascending ? "ascending" : "descending");
        var body = table.tBodies[0];
        var rows = Array.prototype.slice.call(body.querySelectorAll("tr.run-row"));
        rows.sort(function (a, b) {
          var x = cellValue(a, index), y = cellValue(b, index);
          var nx = parseFloat(x), ny = parseFloat(y);
          var bothNumbers = x !== "" && y !== "" && !isNaN(nx) && !isNaN(ny);
          var result;
          if (x === "" && y !== "") result = 1;
          else if (y === "" && x !== "") result = -1;
          else if (bothNumbers) result = nx - ny;
          else result = x.localeCompare(y, undefined, { numeric: true });
          if (x === "" || y === "") return result;
          return ascending ? result : -result;
        });
        rows.forEach(function (row) { body.appendChild(row); });
      });
    });
  });

  var controls = document.getElementById("filters");
  var text = document.getElementById("filter-text");
  var verdict = document.getElementById("filter-verdict");
  var count = document.getElementById("filter-count");
  if (!controls || !text || !verdict) return;
  controls.hidden = false;

  function apply() {
    var query = text.value.trim().toLowerCase();
    var wanted = verdict.value;
    var shown = 0, total = 0;
    tables.forEach(function (table) {
      var visible = 0;
      Array.prototype.forEach.call(table.querySelectorAll("tr.run-row"), function (row) {
        total += 1;
        var ok = (!query || row.textContent.toLowerCase().indexOf(query) !== -1) &&
          (!wanted || row.getAttribute("data-verdict") === wanted);
        row.hidden = !ok;
        if (ok) { visible += 1; shown += 1; }
      });
      var empty = table.querySelector("tr.empty");
      if (empty) empty.hidden = visible !== 0;
    });
    if (count) count.textContent = "Showing " + shown + " of " + total + " runs";
  }
  text.addEventListener("input", apply);
  verdict.addEventListener("change", apply);
  apply();
})();
