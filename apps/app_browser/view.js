/*
 * The overlay in elements of the page: apps/player/view.h for Emscripten. A view
 * is its number in $views, and the first one is the element #overlay of the page.
 * A struct player_rect arrives as the address of its four doubles.
 */
addToLibrary({
  $views: [null],
  $viewRect: (at) => HEAPF64.subarray(at >> 3, (at >> 3) + 4),
  $viewColor: (rgb, alpha) => `rgb(${rgb >> 16} ${rgb >> 8 & 255} ${rgb & 255} / ${alpha})`,
  $viewAdd__deps: ['$views', '$viewRect'],
  $viewAdd: (parent, frame) => {
    const view = document.createElement('div');
    const [x, y, width, height] = viewRect(frame);
    Object.assign(view.style, {
      left: `${x}px`, bottom: `${y}px`, width: `${width}px`, height: `${height}px`,
    });
    views[parent].append(view);
    views.push(view);
    return view;
  },

  player_view_open__deps: ['$views'],
  player_view_open: (out, window, layer, err) => {
    views.push(document.getElementById('overlay'));
    HEAPU32[out >> 2] = views.length - 1;
    return 0;
  },
  player_view_close__deps: ['$views'],
  player_view_close: (view, layer) => {
    Module['bindMouse'](null);
    views[view].replaceChildren();
    views.length = 1;
  },
  player_view_bind_mouse__deps: ['$views'],
  player_view_bind_mouse: (options, menu, brand, hint, detail) => {
    views[options].id = 'settings';
    views[options].parentElement.id = 'panels';
    views[menu].id = 'menu';
    views[brand].id = 'brand';
    views[hint].id = 'playHint';
    views[detail].id = 'menuDetail';
    Module['bindMouse'](views[options]);
  },
  player_view_local_point__deps: ['$views'],
  player_view_local_point: (id, point) => {
    const view = views[id], box = view.getBoundingClientRect();
    HEAPF64[point >> 3] = (HEAPF64[point >> 3] - box.left) * view.offsetWidth / box.width;
    HEAPF64[(point >> 3) + 1] = (box.bottom - HEAPF64[(point >> 3) + 1]) * view.offsetHeight / box.height;
  },
  player_view_pad_zoom: aiming => {
    document.getElementById('padZoom').setAttribute('aria-pressed', !!aiming);
  },
  player_view_mobile_area__deps: ['$viewRect'],
  player_view_mobile_area: area => {
    if (!Module['mobile']) return;
    // Inset both sides equally so the reticle and hit markers stay on the
    // camera axis even when only one edge has a cutout.
    const style = getComputedStyle(document.getElementById('stage'));
    const inset = edge => parseFloat(style.getPropertyValue('--safe-' + edge)) || 0;
    const x = Math.max(inset('left'), inset('right'));
    const y = Math.max(inset('top'), inset('bottom'));
    viewRect(area).set([x, y, innerWidth - 2 * x, innerHeight - 2 * y]);
  },
  player_view_fit__deps: ['$viewRect'],
  player_view_fit: (view, layer, frame) => {
    const [x, y, width, height] = viewRect(frame);
    const bounds = {left: `${x}px`, bottom: `${y}px`, width: `${width}px`, height: `${height}px`};
    Object.assign(document.getElementById('overlay').style, bounds);
    // Scale the fixed-resolution image uniformly, independently of the HUD.
    // Never resize the drawing buffer or allocate new GPU targets on rotation.
    Object.assign(document.getElementById('frame').style, Module['mobile'] ?
      {inset: '0', width: '100%', height: '100%', objectFit: 'cover'} : bounds);
  },
  player_view_fit_group__deps: ['$views'],
  player_view_fit_group: (view, width, height, scale) => {
    Object.assign(views[view].style, {
      width: `${width / scale}px`, height: `${height / scale}px`,
      transform: scale === 1 ? 'none' : `scale(${scale})`,
    });
  },
  player_view_direct__deps: ['$views'],
  player_view_direct: (view, window, layer) => {
    views[view].hidden = true;
  },

  player_view_panel__deps: ['$views', '$viewAdd', '$viewColor'],
  player_view_panel: (parent, frame, rgb, alpha, radius) => {
    const view = viewAdd(parent, frame);
    view.style.backgroundColor = viewColor(rgb, alpha);
    view.style.borderRadius = `${radius}px`;
    return views.length - 1;
  },
  player_view_text__deps: ['$views', '$viewAdd', '$viewColor', '$UTF8ToString'],
  player_view_text: (parent, frame, value, size, weight, rgb) => {
    const view = viewAdd(parent, frame);
    view.className = 'text';
    view.textContent = UTF8ToString(value);
    view.style.fontSize = `${size}px`;
    /* AppKit's regular is 0, its semibold 0.3 and its heavy 0.56. */
    view.style.fontWeight = Math.round(400 + 700 * weight);
    view.style.color = viewColor(rgb, 1);
    return views.length - 1;
  },
  player_view_center_line__deps: ['$views'],
  player_view_center_line: (view, horizontal) => {
    const style = views[view].style;
    style.lineHeight = style.height;
    if (horizontal) {
      style.padding = '0';
      style.textAlign = 'center';
    }
  },
  player_view_write__deps: ['$views', '$UTF8ToString'],
  player_view_write: (view, value) => {
    views[view].textContent = UTF8ToString(value);
  },
  player_view_ink__deps: ['$views', '$viewColor'],
  player_view_ink: (view, rgb, alpha) => {
    views[view].style.color = viewColor(rgb, alpha);
  },
  player_view_fill__deps: ['$views', '$viewColor'],
  player_view_fill: (view, rgb, alpha) => {
    views[view].style.backgroundColor = viewColor(rgb, alpha);
  },
  player_view_fade__deps: ['$views'],
  player_view_fade: (view, alpha) => {
    views[view].style.opacity = alpha;
  },
  player_view_hide__deps: ['$views'],
  player_view_hide: (view, hidden) => {
    if (views[view].hidden != !!hidden)
      views[view].hidden = !!hidden;
  },
  player_view_move__deps: ['$views'],
  player_view_move: (view, x, y) => {
    views[view].style.left = `${x}px`;
    views[view].style.bottom = `${y}px`;
  },
  player_view_place__deps: ['$views', '$viewRect'],
  player_view_place: (view, frame) => {
    const [x, y, width, height] = viewRect(frame);
    Object.assign(views[view].style, {
      left: `${x}px`, bottom: `${y}px`, width: `${width}px`, height: `${height}px`,
    });
  },
  player_view_turn__deps: ['$views'],
  player_view_turn: (view, degrees) => {
    views[view].style.transform = `rotate(${-degrees}deg)`;
  },
});
