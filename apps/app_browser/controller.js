// The menu switch changes input only. Device defaults for rendering stay independent.
const controller = (() => {
  const mobile = !!(navigator.userAgentData?.mobile || /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) ||
    (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1));
  const toggle = document.getElementById('padSwitch');
  const hands = document.querySelectorAll('#padHands button');
  const pad = document.getElementById('pad');
  const crouch = pad.querySelector('[data-pad=crouch]');
  const preference = 'frontline.virtualController';
  const handPreference = 'frontline.controllerHand';
  let enabled = mobile;
  let hand = 'right';
  try {
    const saved = localStorage.getItem(preference);
    if (saved !== null) enabled = saved === 'on';
    if (localStorage.getItem(handPreference) === 'left') hand = 'left';
  } catch { /* Private browsing may block storage. */ }

  function showChoice() {
    toggle.setAttribute('aria-checked', String(enabled));
    document.body.classList.toggle('virtual', enabled);
    for (const button of hands)
      button.setAttribute('aria-pressed', String(button.dataset.hand === hand));
    pad.dataset.hand = hand;
    const moveSide = hand === 'right' ? 'left' : 'right';
    pad.setAttribute('aria-label', `Drag on the ${moveSide} to move and on the ${hand} to aim`);
  }
  showChoice();
  toggle.addEventListener('click', () => {
    enabled = !enabled;
    showChoice();
    toggle.blur();
    try { localStorage.setItem(preference, enabled ? 'on' : 'off'); } catch {}
  });
  for (const button of hands) {
    button.addEventListener('click', () => {
      hand = button.dataset.hand;
      showChoice();
      button.blur();
      try { localStorage.setItem(handPreference, hand); } catch {}
    });
  }

  // Keep compatibility mouse events away from the game's fire and look handlers.
  for (const element of [document.getElementById('padOptions'), pad]) {
    for (const type of ['mousedown', 'mousemove', 'mouseup', 'keydown', 'keyup'])
      element.addEventListener(type, event => event.stopPropagation());
  }
  const fingers = new Map();
  const held = new Set();
  const FIRE = 0, ZOOM = 2, ESC = 27;
  const DEAD_ZONE = 8, REACH = 40;
  function occupied(action) {
    for (const finger of fingers.values())
      if (finger.action === action) return true;
    return false;
  }
  function press(key, down) {
    if (held.has(key) === down) return;
    if (down) held.add(key);
    else held.delete(key);
    Module._page_pad_key(typeof key === 'string' ? key.charCodeAt(0) : key, down);
  }
  function tap(key) {
    press(key, true);
    press(key, false);
  }
  function move(x, y, length) {
    // Ignore taps and small tremors. The simulation has eight movement directions.
    const threshold = length <= DEAD_ZONE ? DEAD_ZONE : length * Math.sin(Math.PI / 8);
    press('W', -y > threshold);
    press('S', y > threshold);
    press('A', -x > threshold);
    press('D', x > threshold);
  }
  function update(finger, event) {
    const x = event.clientX - finger.x, y = event.clientY - finger.y;
    // A tap toggles crouch. A drag from the same spot still aims.
    if (finger.action === 'crouch' && Math.hypot(x, y) > DEAD_ZONE) {
      finger.button.classList.remove('down');
      finger.button = null;
      finger.action = occupied('look') ? null : 'look';
    }
    if (finger.action === 'move') {
      const length = Math.hypot(x, y);
      // Follow a long swipe so reversing never means dragging all the way back.
      if (length > REACH) {
        finger.x = event.clientX - REACH * x / length;
        finger.y = event.clientY - REACH * y / length;
      }
      move(x, y, length);
    } else if (finger.action === 'look' || finger.action === 'fire') {
      // A swipe of about a third of a landscape phone turns 90 degrees.
      const gain = 3300 / Math.max(600, innerWidth);
      Module._page_pad_aim(x * gain, y * gain);
      finger.x = event.clientX;
      finger.y = event.clientY;
    }
  }
  function finish(id, released = false) {
    const finger = fingers.get(id);
    if (!finger) return;
    fingers.delete(id);
    finger.button?.classList.remove('down');
    if (finger.action === 'move') move(0, 0, 0);
    if (finger.action === 'fire') press(FIRE, false);
    if (finger.action === 'crouch' && released) {
      press('C', !held.has('C'));
      crouch.setAttribute('aria-pressed', String(held.has('C')));
    }
    if (pad.hasPointerCapture(id)) pad.releasePointerCapture(id);
  }
  function reset() {
    for (const id of fingers.keys()) finish(id);
    for (const key of held) press(key, false);
    crouch.setAttribute('aria-pressed', 'false');
  }
  pad.addEventListener('pointerdown', event => {
    if (event.button !== 0 || pad.hidden) return;
    event.preventDefault();
    const button = event.target.closest('[data-pad]');
    // Pick a role once. Crossing the middle never swaps the two thumbs.
    const side = event.clientX < innerWidth / 2 ? 'left' : 'right';
    const action = button?.dataset.pad || (side === hand ? 'look' : 'move');
    if (occupied(action)) return;
    const finger = { action, button, x: event.clientX, y: event.clientY };
    fingers.set(event.pointerId, finger);
    pad.setPointerCapture(event.pointerId);
    button?.classList.add('down');
    switch (action) {
      case 'fire': press(FIRE, true); break;
      case 'zoom': tap(ZOOM); break;
      case 'reload': tap('R'); break;
      case 'gate': tap('E'); break;
      case 'pause': reset(); tap(ESC); break;
    }
  });
  pad.addEventListener('pointermove', event => {
    const finger = fingers.get(event.pointerId);
    if (finger) update(finger, event);
  });
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture'])
    pad.addEventListener(type, event => finish(event.pointerId, type === 'pointerup'));
  window.addEventListener('blur', reset);
  window.addEventListener('resize', reset);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) reset();
  });
  return {
    mobile,
    get enabled() { return enabled; },
    ready() { toggle.hidden = captureWanted; },
    play(active) {
      if (!active) reset();
      document.body.classList.toggle('playing', active);
      toggle.hidden = active || !started;
      pad.hidden = !(active && enabled);
    }
  };
})();
