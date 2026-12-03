(function () {
  var page = document.body.dataset.page;
  var $ = function (s) { return document.querySelector(s); };
  function line(el, html, cls) { var d = document.createElement("div"); if (cls) d.className = cls; d.innerHTML = html; el.prepend(d); }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]; }); }
  if (page === "index") return;
  if (typeof io === "undefined") { var st = $("#status"); if (st) st.textContent = "socket.io failed to load"; return; }
  var socket = io();
  var room = page === "attacker" ? "attacker" : $("#node").dataset.name;
  socket.on("connect", function () { $("#status").textContent = "online"; socket.emit("join", { room: room }); });
  socket.on("disconnect", function () { $("#status").textContent = "offline"; });

  function effect(kind, text) {
    var fx = $("#fx"); fx.className = ""; void fx.offsetWidth;
    fx.className = "fx-" + kind.toLowerCase(); fx.textContent = kind === "U2R" ? "⚠ PRIVILEGE ESCALATION ATTEMPT" : (kind === "R2L" ? "⚠ REMOTE LOGIN ATTEMPT" : "");
    setTimeout(function () { fx.className = ""; fx.textContent = ""; }, 3200);
  }

  if (page === "client") {
    socket.on("attack_event", function (e) {
      effect(e.attack);
      line($("#log"), esc(e.ts) + " · " + esc(e.attack) + " injected → detected as <b>" + esc(e.detected) + "</b> (" + (e.confidence * 100).toFixed(1) + "%)", e.correct ? "good" : "warn");
    });
    socket.on("scan_event", function (r) {
      line($("#scanout"), esc(r.file) + ": <b>" + esc(r.verdict) + "</b> (score " + r.score + ", entropy " + r.entropy + ")" + (r.reasons.length ? "<br>" + esc(r.reasons.join("; ")) : ""), r.verdict === "clean" ? "good" : r.verdict === "malicious" ? "bad" : "warn");
    });
    $("#scan").addEventListener("click", function () {
      var f = $("#file").files[0]; if (!f) return;
      var fd = new FormData(); fd.append("file", f);
      fetch("/scan/" + room, { method: "POST", body: fd }).then(function (r) { return r.json(); })
        .then(function (r) { if (r.error) line($("#scanout"), esc(r.error), "bad"); });
    });
  } else {
    socket.on("attack_result", function (e) {
      if (e.error) return line($("#log"), esc(e.error), "bad");
      line($("#log"), esc(e.ts) + " · " + esc(e.attack) + " → " + esc(e.target) + ": detected as " + esc(e.detected) + " (" + (e.confidence * 100).toFixed(1) + "%)", e.correct ? "good" : "warn");
    });
    document.querySelectorAll(".atk").forEach(function (b) {
      b.addEventListener("click", function () {
        socket.emit("launch_attack", { type: b.dataset.type, target: document.querySelector("input[name=target]:checked").value });
      });
    });
  }
})();
