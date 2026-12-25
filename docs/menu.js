// Xun Li let Claude modify (2026-12-25): new file, the menu on top of the main pages. To add a page: add a line to PAGES
// and put <script src="menu.js"></script> right after <body> in that page.
(() => {
  if (window.top !== window.self) return;                 // inside the change log page's frame: it has the menu already
  const PAGES = [
    ['fleet_features.html', 'Features'],
    ['change_logs.html', 'Change logs'],
    ['heterogeneous_fleet_design.html', 'Design doc'],
  ];
  const here = decodeURIComponent(location.pathname.split('/').pop());
  const style = document.createElement('style');
  style.textContent = `
    :root { --menu-h: 40px; }
    html { scroll-padding-top: var(--menu-h); }
    #menu { position: sticky; top: 0; z-index: 10; height: var(--menu-h); box-sizing: border-box; display: flex; align-items: stretch; gap: 4px;
            padding: 0 16px; background: #24292f; font: 600 14px/1 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }
    #menu a { display: flex; align-items: center; padding: 0 12px; color: #d0d7de; text-decoration: none; border-bottom: 3px solid transparent; border-top: 3px solid transparent; }
    #menu a:hover { color: #fff; background: #32383f; }
    #menu a[aria-current] { color: #fff; border-bottom-color: #54aeff; }
    @media print { #menu { display: none; } }`;
  document.head.append(style);
  const menu = document.createElement('nav');
  menu.id = 'menu';
  menu.setAttribute('aria-label', 'Main pages');
  for (const [file, name] of PAGES) {
    const link = document.createElement('a');
    link.href = file;
    link.textContent = name;
    if (file === here) link.setAttribute('aria-current', 'page');
    menu.append(link);
  }
  document.body.before(menu);
})();
