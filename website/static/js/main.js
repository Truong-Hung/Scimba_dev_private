// Scimba showcase site — small progressive-enhancement script.
// No build step, no dependencies.

document.addEventListener("DOMContentLoaded", () => {
  // Navbar shadow/background once the page is scrolled
  const navbar = document.querySelector(".navbar");
  if (navbar) {
    const updateNavbar = () => {
      navbar.classList.toggle("is-scrolled", window.scrollY > 8);
    };
    updateNavbar();
    window.addEventListener("scroll", updateNavbar, { passive: true });
  }

  // Mobile nav toggle
  const toggle = document.getElementById("nav-toggle");
  const links = document.getElementById("nav-links");
  if (toggle && links) {
    toggle.addEventListener("click", () => {
      links.classList.toggle("open");
    });
  }

  // Mobile dropdown (Code menu) toggle on tap
  const dropdown = document.getElementById("code-dropdown");
  if (dropdown && window.matchMedia("(max-width: 720px)").matches) {
    const trigger = dropdown.querySelector("a");
    trigger.addEventListener("click", (e) => {
      if (!dropdown.classList.contains("open")) {
        e.preventDefault();
        dropdown.classList.add("open");
      }
    });
  }

  // Copy-to-clipboard buttons on code blocks
  document.querySelectorAll(".copy-btn[data-copy-target]").forEach((btn) => {
    const target = document.getElementById(btn.dataset.copyTarget);
    if (!target) return;
    btn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(target.textContent);
        const original = btn.textContent;
        btn.textContent = "Copied!";
        btn.classList.add("is-copied");
        setTimeout(() => {
          btn.textContent = original;
          btn.classList.remove("is-copied");
        }, 1800);
      } catch (err) {
        console.error("Copy failed", err);
      }
    });
  });

  // Gallery filtering: one .gallery-group per category, shown or hidden whole
  const filterButtons = document.querySelectorAll(".filter-btn");
  const galleryGroups = document.querySelectorAll(".gallery-group");
  if (filterButtons.length && galleryGroups.length) {
    filterButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        filterButtons.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const filter = btn.dataset.filter;
        galleryGroups.forEach((group) => {
          const show = filter === "all" || group.dataset.category === filter;
          group.style.display = show ? "" : "none";
        });
      });
    });
  }
});
