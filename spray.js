// One reusable world-space batch for both wheels of every visible rider.
// Units are metres and simulation seconds, so slow-motion shots keep the same arcs.
import * as T from './three.js';
import { groundType } from './lines.js';
import { clamp } from './physics.js';
const { min, max, abs, cos, sin, random: r } = Math;
const limit = 1344,
  budgets = [0, 236, 480, 864, limit];
// Grain RGB, haze RGB, rate, fine fraction, grain diameter, lift, drag
const dust = [0.42, 0.27, 0.16, 0.83, 0.69, 0.51, 1, 0.47, 0.042, 1.06, 1.6],
  red = [0.51, 0.25, 0.14, 0.92, 0.62, 0.39, 1.22, 0.52, 0.044, 1, 1.43],
  grit = [0.34, 0.31, 0.28, 0.76, 0.7, 0.61, 0.93, 0.26, 0.047, 0.95, 0.85],
  wet = [0.24, 0.15, 0.087, 0.48, 0.37, 0.26, 0.87, 0.085, 0.064, 0.86, 1.12],
  mud = [0.19, 0.105, 0.058, 0.42, 0.285, 0.18, 1.29, 0.13, 0.071, 1.04, 1.33],
  water = [0.69, 0.8, 0.87, 0.75, 0.86, 0.94, 0.52, 0.27, 0.026, 0.88, 2.94],
  snow = [0.86, 0.93, 1, 0.95, 0.98, 1, 1.33, 0.65, 0.041, 0.96, 2.05],
  ice = [0.72, 0.86, 0.97, 0.87, 0.94, 1, 0.37, 0.29, 0.04, 0.79, 1.66],
  leaf = [0.33, 0.31, 0.125, 0.62, 0.57, 0.36, 0.39, 0.16, 0.051, 0.85, 1.9];
function profile(key, moisture, park) {
  switch (key) {
    case 'snow':
      return snow;
    case 'ice':
      return ice;
    case 'dust':
      return moisture > 0.51 ? wet : red;
    case 'dirt':
      return moisture > 0.69 ? mud : moisture > 0.32 ? wet : park === 5 || park === 0 ? red : dust;
    case 'mud':
      return mud;
    case 'wet':
      return wet;
    case 'grass':
    case 'roots':
      return moisture > 0.4 ? wet : leaf;
    case 'loose':
    case 'gravel':
      return grit;
    case 'rock':
      return moisture > 0.56 ? water : grit;
    default:
      return moisture > 0.15 ? water : null;
  }
}
function createBatch() {
  const g = new T.InstancedBufferGeometry();
  g.setAttribute('position', new T.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, -1, 1, 0, 1, 1, 0], 3));
  g.setIndex([0, 1, 2, 2, 1, 3]);
  for (const key of ['centre', 'pigment', 'shape'])
    g.setAttribute(
      key,
      new T.InstancedBufferAttribute(new Float32Array(limit * 4), 4).setUsage(T.DynamicDrawUsage),
    );
  const mat = new T.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    vertexShader: `
 attribute vec4 centre,pigment,shape;
 varying vec4 ink;
 varying vec2 xy;
 varying float kind;
 void main(){
  vec4 view=viewMatrix*vec4(centre.xyz,1.);
  vec2 q=position.xy;
  float s=sin(shape.x),c=cos(shape.x);
  float width=min(centre.w, max(.001,-view.z)*mix(.017,.19,1.-step(.2,abs(shape.z-1.))));
  view.xy+=mat2(c,s,-s,c)*(q*vec2(width,width*shape.y));
  ink=pigment;
  ink.a*=smoothstep(.34,.93,-view.z);
  xy=q;kind=shape.z+shape.w*.099;
  gl_Position=projectionMatrix*view;
 }`,
    fragmentShader: `
 varying vec4 ink;
 varying vec2 xy;
 varying float kind;
 float hash(vec2 p){
   vec3 h=fract(p.xyx*vec3(.1031,.11369,.13787));h+=dot(h,h.yzx+19.19);
   return fract((h.x+h.y)*h.z);
 }
 float noise(vec2 p){
  vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f);
  return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);
 }
 void main(){
   vec2 p=xy;float seed=fract(kind)*79.;
   float a=ink.a;
   vec3 col=ink.rgb;
   if(kind>=1.&&kind<2.){
     float grain=noise(p*3.+seed)+.48*noise(p*8.-seed);
     a*=smoothstep(.03,.83,.78-dot(p,p)+.69*(grain-.66))*(.21+.81*grain);
   }else if(kind>=2.){
     float q=dot(p*vec2(1.32+.33*p.y,1.),p);
     a*=1.-smoothstep(.56,1.,q);
     col+=vec3(.31)*smoothstep(.31,.6,p.y-p.x);
   }else{
     p+=vec2(.12*sin(p.y*6.+seed),.094*sin(p.x*8.-seed));
     float q=max(abs(p.y+.26*p.x),abs(p.x-.18*p.y));
     q=max(q,abs(p.x*.84-p.y*(.48+.034*seed)));
     q=max(q,.8*dot(p,p)+.15*sin(p.y*3.+seed));
     q=max(q,abs(.74*p.x+.57*p.y+seed*.039));
     a*=1.-smoothstep(.69,.87,q);
     col*=.87+.21*p.y-.15*p.x+.12*smoothstep(.15,.36,p.y+.5*p.x);
   }
   if(a<.009)discard;
   gl_FragColor=vec4(col,a);
 }`,
  });
  const obj = new T.Mesh(g, mat);
  obj.frustumCulled = false;
  obj.renderOrder = 4;
  obj.visible = false;
  return obj;
}
export class Spray {
  constructor() {
    this.mesh = createBatch();
    this.pool = Array.from({ length: limit }, () => ({}));
    this.fraction = new Float32Array(104);
    this.reset();
  }
  reset() {
    this.count = this.head = 0;
    this.clock = -1;
    this.mesh.visible = false;
    this.fraction.fill(0);
  }
  emit(t, b, id, h, scale, wetness, half, lighting) {
    if (!b || b.airborne > 0.38 || b.fall > 0.01 || b.crashed || b.v < 1.25) return;
    const speed = b.v,
      turn = abs(b.lean),
      slip = clamp((b.skid || 0) * 0.42 + b.slide + abs(b.angle - b.vel) * 1.3);
    const brake = b.brake || 0,
      scrub = brake * brake * 1.82 + slip * 2.18 + turn * 0.77;
    const rel = b.angle - t.dir(b.s),
      ca = cos(b.angle),
      sa = sin(b.angle);
    const span = half * cos(b.pitch),
      ds = (span * cos(rel)) / max(0.5, 1 - (t.at(b.s).k || 0) * b.x),
      dx = span * sin(rel);
    for (let f = -1; f <= 1; f += 2) {
      const front = f > 0;
      if (front ? !b.frontDown || b.manual > 0.59 : !b.rearDown) continue;
      const s = b.s + ds * f,
        x = b.x + dx * f,
        p = t.at(s);
      if ((p.void && s < p.start + p.void) || (t.open && t.inGap(s, x))) continue;
      const key = t.surface ? t.surface(s, x) : groundType(p, s, x);
      const mat = profile(key, wetness, t.park);
      if (!mat) continue;
      const idx = id * 2 + (front ? 1 : 0);
      const waterFilm = mat === water ? wetness : mat === grit && key === 'rock' ? 0.32 : 1;
      const load = front ? 0.83 + 0.55 * brake : 1.07 - 0.2 * brake;
      const rate =
        mat[6] * scale * waterFilm * load * min(1.67, speed / 12) * (1 + scrub + min(1, b.hit || 0) * 0.66);
      let quota = this.fraction[idx] + h * rate * 67;
      this.fraction[idx] = quota % 1;
      if (quota < 1) continue;
      const o = t.pos(s, x),
        y = t.road(s, p, x);
      // A replay may predate the contact flags. Reject a dangling wheel
      // using the same clearance tolerance as the suspension model.
      if (b.y + f * half * sin(b.pitch) - y > 0.27) continue;
      const slope = t.grade(s, p, x) * cos(rel) + (t.open ? t.cross(s, x) * sin(rel) : 0);
      const vx = speed * cos(b.pitch),
        slideSign = sin(b.vel - b.angle);
      for (let i = 0; i < min(36, Math.floor(quota)); i++) {
        const a = this.pool[this.head];
        this.head = (this.head + 1) % this.cap;
        const fine = r() < mat[7] * (mat === grit ? 1 - 0.91 * wetness : 1);
        const spray = mat === water || (!fine && (mat === mud || mat === wet) && r() < 0.37);
        const flick = front && r() < (id === 0 ? 0.73 : 0.28);
        const lateral =
          ((r() - 0.5) * 2.0 + slideSign * 1.48 + (front ? b.bar : 0)) * (0.83 + r() * 1.7 + scrub * 0.44);
        const v = flick
          ? vx + (speed / (speed + 6)) * (2.9 + 4.13 * r())
          : vx * (0.08 + r() * 0.53) - r() * (0.63 + scrub);
        const pop = mat[9] * min(1.3, 0.22 + speed / 17) * (0.64 + r() * 2.35 + min(scrub, 3) * 0.51);
        a.x = o[0] + ca * (r() - 0.5) * 0.048;
        a.z = o[2] + sa * (r() - 0.5) * 0.048;
        a.y = y + 0.028;
        a.ground = y;
        a.slope = slope;
        a.v = v;
        a.vx = sa * v + ca * lateral;
        a.vz = -ca * v + sa * lateral;
        a.vy = slope * v + pop * (flick ? 1.41 : 1) * (fine ? (flick ? 0.89 : 0.63) : 1);
        a.drag = fine ? (flick ? 1.37 : 3.22) : mat[10] * (flick ? 0.39 : 1);
        a.gravity = fine ? (mat === snow ? 3.75 : 1.57) : 9.81;
        a.age = 0;
        a.life = fine ? 0.4 + 0.49 * r() : 0.26 + 0.44 * r();
        a.radius = fine ? 0.055 + 0.116 * r() : mat[8] * (0.18 + 0.58 * r() ** 2) * (spray ? 0.63 : 1);
        a.turn = r() * 6.28;
        a.spin = (r() - 0.5) * (fine ? 2.7 : 16);
        a.seed = r();
        a.aspect = spray && !fine ? 1.32 + r() * 1.68 : 0.53 + 0.68 * r();
        a.opacity =
          (fine ? (mat === snow ? 0.275 : 0.32) : mat === water ? 0.57 : 0.94) *
          (id === 0 && fine ? 0.71 : 1);
        a.kind = fine ? 1 : spray ? 2 : 0;
        const tint = lighting * (0.76 + 0.45 * r()) * (wetness > 0 && mat === grit ? 1 - 0.36 * wetness : 1);
        const off = fine ? 3 : 0;
        a.red = mat[off] * tint;
        a.green = mat[off + 1] * tint;
        a.blue = mat[off + 2] * tint;
        this.spawned++;
      }
    }
  }
  update(t, b, rivals, level, wetness, half, lighting, adapt = 1) {
    const clock = b.worldClock ?? b.elapsed;
    let h = clock - this.clock;
    const cap = budgets[level];
    if (this.cap !== cap || this.clock < 0 || h < 0 || h > 0.47 || abs(this.last - b.s) > 13) {
      this.reset();
      this.cap = cap;
      for (let a of this.pool) a.life = 0;
      h = 0;
    }
    this.clock = clock;
    this.last = b.s;
    this.spawned = 0;
    if (h === 0) return;
    h = min(0.09, h);
    const scale = (0.4 + 0.2 * level) * adapt;
    let left = 2 + level * 3;
    for (let j = 0; j < rivals.length && left > 0; j++) {
      const o = rivals[j],
        v = o.b;
      if (!v) continue;
      const d = (v.s - b.s) ** 2 + (v.x - b.x) ** 2,
        range = 11 + level * 7;
      if (d > range * range) continue;
      left--;
      this.emit(t, v, 1 + o.id, h, scale * 0.67 * (1 - d / (range * range)), wetness, 0.64, lighting);
    }
    this.emit(t, b, 0, h, scale, wetness, half, lighting);
    const g = this.mesh.geometry,
      { centre, pigment, shape } = g.attributes;
    let n = 0;
    for (let i = 0; i < cap; i++) {
      const a = this.pool[i];
      if (!a.life) continue;
      a.age += h;
      if (a.age >= a.life) {
        a.life = 0;
        continue;
      }
      const drag = Math.exp(-a.drag * h);
      const v0 = a.v;
      a.vx *= drag;
      a.vz *= drag;
      a.v *= drag;
      a.x += a.vx * h;
      a.z += a.vz * h;
      a.ground += a.v * a.slope * h;
      a.vy += a.slope * (a.v - v0) - a.gravity * h;
      a.y += a.vy * h;
      if (a.y < a.ground) {
        a.life = 0;
        continue;
      }
      const u = a.age / a.life;
      centre.setXYZW(n, a.x, a.y, a.z, a.radius * (a.kind === 1 ? 1 + u * 2.3 : 1));
      pigment.setXYZW(n, a.red, a.green, a.blue, a.opacity * min(1, (1 - u) * (a.kind === 1 ? 1.3 : 3.5)));
      shape.setXYZW(n, a.turn + a.spin * a.age, a.aspect, a.kind, a.seed);
      n++;
    }
    this.count = g.instanceCount = n;
    this.mesh.visible = !!n;
    if (n)
      for (const a of [centre, pigment, shape]) {
        a.clearUpdateRanges();
        a.addUpdateRange(0, n * 4);
        a.needsUpdate = true;
      }
  }
}
