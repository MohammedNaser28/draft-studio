/* ==========================================================================
   Draft Studio — Landing Page Interactions (Vanilla JS, Zero Dependencies)
   ========================================================================== */

(() => {
  "use strict";

  // ── 1. Light / Dark Studio Before-After Slider ────────────────────────────
  const compareStage = document.getElementById("compare-stage");
  const presetBtns = document.querySelectorAll(".preset-btn");

  if (compareStage) {
    let split = 50;
    let dragging = false;

    const setSplit = (pct) => {
      split = Math.max(0, Math.min(100, pct));
      compareStage.style.setProperty("--split", `${split.toFixed(1)}%`);
      compareStage.setAttribute("aria-valuenow", String(Math.round(split)));
      presetBtns.forEach((b) => {
        const target = Number(b.dataset.split);
        b.classList.toggle("active", Math.abs(target - split) < 2);
      });
    };

    const updateFromClientX = (clientX) => {
      const rect = compareStage.getBoundingClientRect();
      if (rect.width <= 0) return;
      setSplit(((clientX - rect.left) / rect.width) * 100);
    };

    compareStage.addEventListener("pointerdown", (e) => {
      dragging = true;
      compareStage.setPointerCapture(e.pointerId);
      updateFromClientX(e.clientX);
    });

    compareStage.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      updateFromClientX(e.clientX);
    });

    const endDrag = () => {
      dragging = false;
    };
    compareStage.addEventListener("pointerup", endDrag);
    compareStage.addEventListener("pointercancel", endDrag);

    compareStage.addEventListener("keydown", (e) => {
      const step = e.shiftKey ? 10 : 4;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        setSplit(split - step);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        setSplit(split + step);
      } else if (e.key === "Home") {
        e.preventDefault();
        setSplit(0);
      } else if (e.key === "End") {
        e.preventDefault();
        setSplit(100);
      }
    });

    presetBtns.forEach((btn) => {
      btn.addEventListener("click", () => setSplit(Number(btn.dataset.split)));
    });
  }

  // ── 2. Five Papers & Three Grids Live Switcher ────────────────────────────
  const surfaceBtns = document.querySelectorAll("[data-surface]");
  const srcAvif = document.getElementById("surface-src-avif");
  const srcWebp = document.getElementById("surface-src-webp");
  const surfaceImg = document.getElementById("surface-img");
  const surfaceStatus = document.getElementById("surface-status");
  const surfaceFrame = document.getElementById("surface-frame");

  surfaceBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const stem = btn.dataset.surface;
      const desc = btn.dataset.desc || "";
      surfaceBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");

      if (srcAvif) srcAvif.srcset = `assets/img/${stem}-2400.avif`;
      if (srcWebp) srcWebp.srcset = `assets/img/${stem}-1200.webp 1200w, assets/img/${stem}-2400.webp 2400w`;
      if (surfaceImg) {
        surfaceImg.src = `assets/img/${stem}-2400.webp`;
        surfaceImg.alt = `Pavilion Elevation Study — ${desc}`;
      }
      if (surfaceStatus) surfaceStatus.textContent = desc;
      if (surfaceFrame) {
        surfaceFrame.dataset.lightboxSrc = `assets/img/${stem}-2400.webp`;
        surfaceFrame.dataset.lightboxCaption = desc;
      }
    });
  });

  // ── 3. Feature & Study View Swappers (Tools, Text/Math, Study) ────────────
  const swapMeta = {
    tools: {
      wheel: {
        src: "assets/img/radial-wheel-closeup-740.webp",
        cap: "Radial wheel close-up · 2× Retina capture",
        lb: "12-tool Radial Wheel with Pen active and Shapes pill",
      },
      canvas: {
        src: "assets/img/pavilion-light-2400.webp",
        cap: "Full Light Studio workspace with brush panel",
        lb: "Full Light Studio workspace with radial wheel and brush properties",
      },
    },
    textmath: {
      text: {
        src: "assets/img/text-2400.webp",
        cap: "Four bundled studio fonts incl. RTL Arabic",
        lb: "Editable Text tool — IBM Plex Sans, handwritten Caveat, and RTL Arabic",
      },
      math: {
        src: "assets/img/math-2400.webp",
        cap: "Rendered LaTeX equation via STIX Two Math",
        lb: "Math tool — Studio Coral LaTeX equation rendered directly on the sketch",
      },
    },
    study: {
      clean: {
        src: "assets/img/pavilion-light-2400.webp",
        lb: "Finished Pavilion Elevation Study in Light Studio",
      },
      settings: {
        src: "assets/img/settings-panel-2400.webp",
        lb: "Workspace & Canvas settings popover on Pavilion Elevation Study",
      },
    },
  };

  document.querySelectorAll("[data-swap-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.swapTarget;
      const view = btn.dataset.swapView;
      document.querySelectorAll(`[data-swap-target="${target}"]`).forEach((b) => {
        const isActive = b === btn;
        b.classList.toggle("active", isActive);
        b.setAttribute("aria-selected", String(isActive));
      });

      const views = swapMeta[target];
      if (!views) return;
      Object.keys(views).forEach((v) => {
        const el = document.getElementById(`${target}-view-${v}`);
        if (el) el.hidden = v !== view;
      });

      const info = views[view];
      const capEl = document.getElementById(`${target}-caption`);
      if (capEl && info.cap) capEl.textContent = info.cap;
      const frame = document.getElementById(`${target}-frame`);
      if (frame && info) {
        frame.dataset.lightboxSrc = info.src;
        frame.dataset.lightboxCaption = info.lb;
      }
    });
  });

  // ── 4. Pure Vector SVG Export Zoom Inspector ──────────────────────────────
  const svgImg = document.getElementById("svg-zoom-img");
  const svgZoomBtns = document.querySelectorAll("[data-svg-zoom]");
  svgZoomBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const scale = Number(btn.dataset.svgZoom) || 1;
      svgZoomBtns.forEach((b) => b.classList.toggle("active", b === btn));
      if (svgImg) {
        svgImg.style.transform = scale === 1 ? "scale(1)" : `scale(${scale})`;
      }
    });
  });

  // ── 5. Lightbox for High-Res Stills ───────────────────────────────────────
  const lightbox = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  const lbCap = document.getElementById("lightbox-caption");
  const lbClose = document.getElementById("lightbox-close");

  const closeLightbox = () => {
    if (!lightbox) return;
    lightbox.classList.remove("open");
    if (lbImg) lbImg.src = "";
  };

  document.querySelectorAll(".zoomable").forEach((el) => {
    el.addEventListener("click", () => {
      const src = el.dataset.lightboxSrc;
      const cap = el.dataset.lightboxCaption || "";
      if (!src || !lightbox || !lbImg) return;
      lbImg.src = src;
      lbImg.alt = cap;
      if (lbCap) lbCap.textContent = cap;
      lightbox.classList.add("open");
    });
  });

  if (lbClose) lbClose.addEventListener("click", closeLightbox);
  if (lightbox) {
    lightbox.addEventListener("click", (e) => {
      if (e.target === lightbox) closeLightbox();
    });
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && lightbox && lightbox.classList.contains("open")) {
      closeLightbox();
    }
  });

  // ── 6. OS Auto-Detection for v0.2.1 Download Cards ────────────────────────
  const detectOS = () => {
    const ua = (navigator.userAgent || "").toLowerCase();
    const plat = (navigator.userAgentData?.platform || navigator.platform || "").toLowerCase();
    if (plat.includes("mac") || ua.includes("mac os")) return "macos";
    if (plat.includes("win") || ua.includes("windows")) return "windows";
    if (plat.includes("linux") || ua.includes("linux")) return "linux";
    return null;
  };

  const detected = detectOS();
  const names = { linux: "Linux", macos: "macOS", windows: "Windows" };
  if (detected) {
    const card = document.querySelector(`.platform-card[data-os="${detected}"]`);
    if (card) card.classList.add("is-detected");
    const heroLbl = document.getElementById("hero-download-label");
    if (heroLbl && names[detected]) {
      heroLbl.textContent = `Download for ${names[detected]}`;
    }
  }

  // ── 7. Copy Buttons (Build from source + per-OS commands) ─────────────────
  const copyBtn = document.getElementById("copy-source-btn");
  if (copyBtn) {
    const cmds = [
      "git clone https://github.com/MohammedNaser28/draft-studio",
      "cd draft-studio",
      "cargo run --release",
    ].join("\n");

    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(cmds);
        copyBtn.textContent = "Copied!";
        setTimeout(() => {
          copyBtn.textContent = "Copy commands";
        }, 1800);
      } catch {
        copyBtn.textContent = "Select & copy above";
      }
    });
  }

  document.querySelectorAll("[data-copy]").forEach((btn) => {
    const isIconBtn = btn.classList.contains("copy-icon");
    const origHtml = btn.innerHTML;
    const origLabel = btn.getAttribute("aria-label") || "Copy";
    const checkSvg =
      '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 8.5l3.2 3.2L13 4.8"/></svg>';

    btn.addEventListener("click", async () => {
      const text = btn.dataset.copy;
      if (!text) return;
      try {
        await navigator.clipboard.writeText(text);
        if (isIconBtn) {
          btn.classList.add("is-copied");
          btn.innerHTML = checkSvg;
          btn.setAttribute("aria-label", "Copied");
          setTimeout(() => {
            btn.classList.remove("is-copied");
            btn.innerHTML = origHtml;
            btn.setAttribute("aria-label", origLabel);
          }, 1600);
        } else {
          btn.textContent = "Copied";
          setTimeout(() => {
            btn.textContent = "Copy";
          }, 1600);
        }
      } catch {
        if (!isIconBtn) btn.textContent = "Select";
      }
    });
  });

  // ── 8. Subtle Scroll Reveal ───────────────────────────────────────────────
  const reveals = document.querySelectorAll(".reveal");
  if ("IntersectionObserver" in window && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            io.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08, rootMargin: "0px 0px -40px 0px" }
    );
    reveals.forEach((el) => io.observe(el));
  } else {
    reveals.forEach((el) => el.classList.add("is-visible"));
  }

  // ── 9. Latest Release (data generated at deploy time; hardcoded links remain on any failure) ──
  const releaseSuffixes = { linux: ".AppImage", macos: ".dmg", windows: ".zip" };
  fetch("release-data.json")
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      if (!data || !data.available) return;
      const tag = data.tag;

      const heroLbl = document.getElementById("hero-download-label");
      if (heroLbl && tag) {
        heroLbl.textContent =
          detected && names[detected] ? `Download ${tag} for ${names[detected]}` : `Download ${tag}`;
      }
      const verEl = document.getElementById("get-version");
      if (verEl && tag) verEl.textContent = `Get Draft Studio · ${tag}`;
      const footVer = document.getElementById("footer-version");
      if (footVer && tag) footVer.textContent = tag;
      const footLink = document.getElementById("footer-release-link");
      if (footLink && data.html_url && data.html_url.startsWith("https://")) footLink.href = data.html_url;

      const meta = document.getElementById("latest-release-meta");
      if (meta && data.published_at) {
        const d = new Date(data.published_at);
        const when = Number.isNaN(d.getTime())
          ? data.published_at
          : d.toLocaleDateString(undefined, { year: "numeric", month: "long", day: "numeric" });
        meta.textContent = `Latest release ${tag} · published ${when}`;
        meta.hidden = false;
      }

      const assets = Array.isArray(data.assets) ? data.assets : [];
      const assetNames = new Set(assets.map((a) => a.name));
      document.querySelectorAll(".platform-card").forEach((card) => {
        const suffix = releaseSuffixes[card.dataset.os];
        if (!suffix) return;
        const dl = card.querySelector(".platform-dl");
        const sha = card.querySelector(".platform-sha");
        const metaLine = card.querySelector(".platform-meta");
        const asset = assets.find((a) => a.name && a.name.endsWith(suffix));
        if (!asset) {
          if (dl) {
            dl.href = "#get";
            dl.textContent = "Not in latest release";
          }
          if (sha) sha.hidden = true;
          return;
        }
        const url = asset.browser_download_url || "";
        if (dl && url.startsWith("https://")) dl.href = url;
        if (sha) {
          if (url.startsWith("https://") && assetNames.has(`${asset.name}.sha256`)) {
            sha.href = `${url}.sha256`;
          } else {
            sha.hidden = true;
          }
        }
        if (metaLine && asset.size) {
          metaLine.textContent = metaLine.textContent.replace(/[\d.]+ MB/, `${(asset.size / 1048576).toFixed(2)} MB`);
        }
      });

      const notes = [data.changelog, data.body].filter(Boolean).join("\n\n---\n\n");
      const box = document.getElementById("release-notes-box");
      const pre = document.getElementById("release-notes-text");
      if (box && pre && notes.trim()) {
        pre.textContent = notes.trim();
        box.hidden = false;
      }
    })
    .catch(() => {
      /* Keep the built-in download links as-is. */
    });
})();
