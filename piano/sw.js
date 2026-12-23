// 파일을 고치면 V를 올린다. 다른 앱의 캐시는 건드리지 않는다.
const P='sakura-piano-',V=P+'v1';
const FILES=['./','manifest.webmanifest','icon-192.png','icon-512.png'];
for(let m=21;m<=108;m+=3)FILES.push(`audio/m${m}.mp3`);
self.addEventListener('install',e=>e.waitUntil(caches.open(V).then(c=>c.addAll(FILES)).then(()=>self.skipWaiting())));
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(x=>x.startsWith(P)&&x!=V).map(x=>caches.delete(x)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{
 const q=e.request,u=new URL(q.url);if(q.method!='GET')return;
 const font=/^fonts\.(googleapis|gstatic)\.com$/.test(u.hostname);
 if(u.origin!=location.origin&&!font)return;
 const put=r=>{if(r.ok){const c=r.clone();e.waitUntil(caches.open(V).then(x=>x.put(q.mode=='navigate'?'./':q,c)))}return r};
 // 화면은 새 버전 먼저, 음원과 글꼴은 저장된 것 먼저
 if(q.mode=='navigate')e.respondWith(fetch(q).then(put).catch(()=>caches.open(V).then(c=>c.match('./'))));
 else e.respondWith(caches.open(V).then(c=>c.match(q)).then(r=>r||fetch(q).then(put)));
});
