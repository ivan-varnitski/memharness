// Runs before the first paint, so that a chosen theme never flashes in the other one.
{
  let theme = null;
  try { theme = localStorage.getItem('theme'); } catch { /* storage is switched off: the theme of the system */ }
  if (theme === 'light' || theme === 'dark') document.documentElement.dataset.theme = theme;
}
