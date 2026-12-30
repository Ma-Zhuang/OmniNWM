const $ = id => document.getElementById(id);
const field = fieldViewer(document.querySelector('canvas'));
const views = ['rgb', 'depth', 'semantics', 'occupancy', 'lidar', 'raw', 'refined'];
const scenes = document.querySelectorAll('[data-scene]');
const guide = document.querySelector('dialog');
let frames = [], index = 0, playing = false, timer, revision = 0;

function play(value) {
  clearTimeout(timer);
  playing = value;
  $('play').textContent = playing ? 'Pause' : 'Play';
  if (playing) schedule(0);
}

function schedule(elapsed) {
  const interval = 1000 / (12 * Number($('rate').value));
  timer = setTimeout(() => show(index + 1), Math.max(0, interval - elapsed));
}

function fail(error) {
  play(false);
  $('status').textContent = error.message;
  $('seek').disabled = $('play').disabled = $('next').disabled = true;
}

async function show(frame) {
  clearTimeout(timer);
  const ticket = ++revision;
  const start = performance.now();
  const i = (frame + frames.length) % frames.length;
  const data = frames[i];
  try {
    // Commit all panels together. A more recent seek cancels this draw.
    const images = await Promise.all(views.map(async id => {
      const image = new Image();
      image.id = id;
      image.alt = '';
      image.src = data[id];
      await image.decode();
      return image;
    }));
    if (ticket !== revision) return;
    for (const image of images) $(image.id).replaceWith(image);
    field.seek(i);
    index = i;
    $('counter').value = String(i + 1).padStart(2, '0') + ' / ' + frames.length;
    $('seek').value = i;
    $('pose').textContent = data.camera[0].toFixed(2) + ' m · ' + data.camera[1] + '°';
    $('speed').textContent = data.speed.toFixed(1) + ' km/h';
    $('turn').textContent = data.yaw.toFixed(1) + '°/s';
    $('path').setAttribute('points', data.route || '');
    if (playing) schedule(performance.now() - start);
  } catch (error) {
    if (ticket === revision) fail(error);
  }
}

async function selectScene(button) {
  const ticket = ++revision;
  play(false);
  frames = [];
  field.clear();
  for (const item of scenes) item.setAttribute('aria-pressed', item === button);
  for (const id of views) $(id).removeAttribute('src');
  for (const id of ['pose', 'turn', 'speed']) $(id).textContent = '';
  $('path').setAttribute('points', '');
  $('status').textContent = 'Loading scene…';
  $('counter').value = '—';
  $('seek').value = 0;
  $('restart').disabled = $('play').disabled = $('next').disabled = $('seek').disabled = true;
  try {
    const response = await fetch('scenes/' + button.dataset.scene + '.json');
    if (!response.ok) throw Error('Unable to load the recording.');
    const scene = await response.json();
    if (ticket !== revision) return;
    field.set(scene.map);
    frames = scene.frames;
    $('seek').max = frames.length - 1;
    $('status').textContent = button.textContent;
    $('restart').disabled = $('play').disabled = $('next').disabled = $('seek').disabled = false;
    play(!guide.open);
    show(0);
  } catch (error) {
    if (ticket === revision) fail(error);
  }
}

function seek(i) {
  play(false);
  show(i);
}

$('restart').onclick = () => {
  field.reset();
  play(true);
  show(0);
};
$('top').onclick = () => field.reset(true);
$('reset').onclick = () => field.reset();
$('help').onclick = () => {
  play(false);
  guide.showModal();
};
$('play').onclick = () => play(!playing);
$('next').onclick = () => seek(index + 1);
$('seek').oninput = () => seek(Number($('seek').value));
$('route').onclick = () => {
  const hide = $('route').getAttribute('aria-pressed') === 'true';
  $('route').setAttribute('aria-pressed', !hide);
  $('path').style.display = hide ? 'none' : '';
};
window.onkeydown = e => {
  if (e.metaKey || e.altKey || e.ctrlKey || guide.open || $('play').disabled || e.target.matches('select')) return;
  if (e.code === 'Space') {
    e.preventDefault();
    if (!e.repeat) play(!playing);
  } else if (e.code === 'ArrowLeft' || e.code === 'ArrowRight') {
    e.preventDefault();
    seek(index + (e.code === 'ArrowLeft' ? -1 : 1));
  }
};
for (const button of scenes) button.onclick = () => selectScene(button);
selectScene(scenes[0]);
