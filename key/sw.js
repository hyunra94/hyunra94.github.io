// 화면은 새 버전을 먼저 받고, 인터넷이 없으면 저장해 둔 것을 쓴다
const C='keymap-box-3',SHELL=['./','manifest.webmanifest','icon-192.png','duck.webp'];
self.addEventListener('install',e=>e.waitUntil(caches.open(C).then(c=>c.addAll(SHELL)).then(()=>self.skipWaiting())));
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(ks=>Promise.all(ks.filter(k=>k.startsWith('keymap-box-')&&k!==C).map(k=>caches.delete(k)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{
  const r=e.request,u=new URL(r.url);if(r.method!=='GET')return;
  const font=/^(fonts\.(googleapis|gstatic)\.com|hangeul\.pstatic\.net)$/.test(u.hostname);
  if(u.origin!==location.origin&&!font)return;
  const net=()=>(r.mode==='navigate'?fetch(r.url,{cache:'no-cache'}):fetch(r)).then(async x=>{if(x.ok||x.type==='opaque'){const c=await caches.open(C);await c.put(r.mode==='navigate'?'./':r,x.clone())}return x});
  if(font)e.respondWith(caches.match(r).then(m=>m||net()));
  else e.respondWith(net().catch(()=>caches.match(r.mode==='navigate'?'./':r).then(m=>m||Response.error())));
});
