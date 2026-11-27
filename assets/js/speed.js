(function () {
  const figure = document.querySelector('[data-speed-explorer]');
  if (!figure) return;
  const select = figure.querySelector('select');
  function update() {
    const option = select.selectedOptions[0];
    const depth = Number(option.value);
    figure.querySelectorAll('[data-through]').forEach(row => {
      const filled = Number(row.dataset.through) <= depth;
      row.querySelectorAll('[data-prompt]').forEach(cell => {
        cell.setAttribute('class', filled ? 'fg-prompt' : 'fg-absent');
      });
    });
    const cut = figure.querySelector('[data-cut]');
    cut.setAttribute('transform', 'translate(0,' + (33 + (32 - depth) / 4 * 25) + ')');
    cut.querySelector('text').textContent = 'K = ' + depth;
    figure.querySelectorAll('[data-reading]').forEach(el => {
      el.textContent = option.dataset[el.dataset.reading];
    });
  }
  select.addEventListener('change', update);
  update();
  figure.querySelector('.speed-control').hidden = false;
})();
