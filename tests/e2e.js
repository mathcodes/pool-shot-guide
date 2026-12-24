// End-to-end browser test: node tests/e2e.js  (needs: npm i -g playwright; server on :8021)
const {chromium}=require('playwright');
const BASE=process.env.BASE||'http://localhost:8021';
let fails=0;const ok=(c,m)=>{console.log((c?'PASS ':'FAIL ')+m);if(!c)fails++};
(async()=>{
const b=await chromium.launch();const p=await b.newPage({viewport:{width:1300,height:1000}});
const errs=[];p.on('pageerror',e=>errs.push(e.message));p.on('console',m=>{if(m.type()==='error')errs.push(m.text())});
const opts=()=>p.$$eval('#opts .opt',e=>e.length);

// 1. Random -> Approve shows options (the reported bug), with the progress bar appearing
await p.goto(BASE);
await p.click('#rand');await p.waitForSelector('#review:not([hidden])');
const barSeen=p.waitForFunction(()=>document.querySelector('#bar').classList.contains('on'),null,{timeout:5000}).then(()=>true,()=>false);
// 0. Move balls: drag, nudge, snap all
await p.click('#moveBtn');
const nb=await p.$$eval('#handles .hd',e=>e.length);ok(nb===await p.$$eval('#all button',e=>e.length)&&nb>0,'move mode shows a circle per ball');
ok(await p.$eval('#ov',e=>e.style.visibility==='hidden'),'overlay hidden while moving');
const hb=await (await p.$('#handles .hd:nth-child(2)')).boundingBox();
await p.mouse.move(hb.x+hb.width/2,hb.y+hb.height/2);await p.mouse.down();
await p.mouse.move(hb.x+hb.width/2+6,hb.y+hb.height/2-4,{steps:6});
ok(await p.isVisible('#loupe'),'magnifier shows while dragging');
await p.mouse.up();await p.waitForFunction(()=>/^Moved/.test(document.querySelector('#rep').textContent),null,{timeout:10000});
ok(/snapped it to the ball outline/.test(await p.textContent('#rep')),'drag + let go snaps back to the ball: '+await p.textContent('#rep'));
await p.click('#handles .hd:nth-child(3)');await p.waitForSelector('#nudge:not([hidden]) .npad');
await p.click('#nudge [aria-label=Right]');await p.click('#nudge [aria-label=Right]');
await p.waitForFunction(()=>/to \(/.test(document.querySelector('#rep').textContent),null,{timeout:10000});ok(true,'nudge moves without snapping');
await p.click('#snapAll');await p.waitForFunction(()=>/^Snapped/.test(document.querySelector('#rep').textContent),null,{timeout:10000});
ok(/Snapped \d+ balls/.test(await p.textContent('#rep')),'snap all: '+await p.textContent('#rep'));
await p.screenshot({path:'/tmp/e2e-move.png'});
await p.click('#moveBtn');ok(await p.$eval('#handles',e=>e.hidden),'Done moving hides the circles');
await p.click('#approve');await p.waitForSelector('#opts .opt',{timeout:30000});ok(await p.isHidden('#moveBar'),'move controls hidden on results');
// fresh table for the rest of the run (true-size balls can legitimately leave a group with no shot)
await p.click('#rand');await p.waitForSelector('#review:not([hidden])');ok(await p.isVisible('#moveBar'),'move controls shown for a new table');
await p.click('#approve');await p.waitForSelector('#opts .opt',{timeout:30000});
ok(await opts()===3,'random: Approve shows 3 options');ok(await barSeen,'progress bar shown while working');
ok(await p.$$eval('#opts .playbtn',e=>e.every(x=>x.textContent.trim()==='Shoot')),'button is named Shoot');
ok(await p.$$eval('#opts .cut svg',e=>e.length)===3,'cut diagrams present');
// 1b. Show the math: dialog with every section, closes again
await p.click('#opts .opt:nth-child(1) .mathlink');await p.waitForSelector('#mathBody details.msec',{timeout:15000});
ok(await p.$eval('#mathDlg',d=>d.open),'math dialog opens');
const secs=await p.$$eval('#mathBody details.msec summary',e=>e.map(x=>x.textContent));
ok(secs.length>=10&&secs.some(t=>t.includes('event by event'))&&secs.some(t=>t.includes('Where every ball ends up')),'math has all sections: '+secs.length);
ok(await p.$$eval('#mathBody .mstep',e=>e.length)>=25,'math has worked steps');
await p.screenshot({path:'/tmp/e2e-math.png'});
await p.click('#mathClose');ok(!(await p.$eval('#mathDlg',d=>d.open)),'math dialog closes');
const lastIdx=await opts();await p.click(`#opts .opt:nth-child(${lastIdx}) .mathlink`);await p.waitForSelector('#mathBody details.msec');
ok((await p.textContent('#mathTitle')).length>5,'math for the last option (often the safety) loads');await p.keyboard.press('Escape');
// 2. group chooser re-ranks
await p.click('#seg2 button:nth-child(2)');await p.waitForTimeout(1500);ok(await opts()>=1,'group switch to solids keeps options');
// 3. Shoot x3 then Undo
// (a random layout can legitimately run out of clear shots; then the page must say so)
for(let k=1;k<=3;k++){await p.click('#opts .opt:nth-child(1) .playbtn');await p.waitForFunction(n=>document.querySelector('#playnote').textContent.includes('Shot '+n),k,{timeout:30000});
  const n=await opts(),none=/No clear shot|Table cleared/.test(await p.textContent('#opts')+await p.textContent('#playnote'));ok(n>=1||none,'shoot #'+k+' re-ranks ('+(n||'no shot left')+')');if(!n)break;}
await p.click('#undo');await p.waitForFunction(()=>document.querySelector('#playnote').textContent.includes('Undid'),null,{timeout:15000});ok(true,'undo works');
// 4. Back to review then Approve again
await p.click('#back');await p.waitForSelector('#review:not([hidden])');ok(await p.isVisible('#moveBar'),'move controls back on review');await p.click('#approve');await p.waitForSelector('#opts .opt');ok(await opts()>=1,'back + approve again works');
// 5. New random table after results
await p.click('#rand');await p.waitForSelector('#review:not([hidden])');await p.click('#approve');await p.waitForSelector('#opts .opt');ok(await opts()===3,'new random table after results -> approve works');
// 6. Tap edit: remove last point, add one, build, approve
await p.click('#back');await p.click('#tabTap');await p.waitForSelector('#ptable tbody tr');
const n0=await p.$$eval('#ptable tbody tr',e=>e.length);
await p.click('#ptable tbody tr:last-child button');await p.click('#photo',{position:{x:300,y:200}});
const v=await p.$$eval('#ptable tbody tr:last-child select option:not([disabled])',o=>o.map(x=>x.value).filter(Boolean)[0]);
await p.selectOption('#ptable tbody tr:last-child select',v);await p.click('#build');await p.waitForTimeout(1500);
ok(await p.$$eval('#all button',e=>e.length)===n0-6,'tap edit rebuilt table');
await p.click('#approve');await p.waitForSelector('#opts .opt');ok(await opts()>=1,'approve after edit');
// 7. Rails viewer
await p.click('#back');await p.click('#rails');await p.waitForSelector('#railStage svg');
ok(await p.$$eval('#railList button',e=>e.length)>=15,'rails: 15+ entries listed');
const t1=await p.textContent('#railTitle');await p.click('#railNext');ok((await p.textContent('#railTitle'))!==t1,'rails: Next changes the shot');
await p.click('#railFilter button:nth-child(3)');ok(await p.$$eval('#railList button',e=>e.length)===4,'rails: Banks filter = 4');
await p.click('#railsBack');ok(await p.isVisible('#review'),'rails: Back returns to review');
// 8. photo upload flow
await p.goto(BASE);
ok(await p.$eval('#fileLib',e=>!e.hasAttribute('capture'))&&await p.$eval('#fileCam',e=>e.getAttribute('capture')==='environment'),'library picker has no camera-only capture; camera button does');
await p.setInputFiles('#fileLib',__dirname+'/fixtures/game_table.jpg');ok(/Selected/.test(await p.textContent('#picked')),'chosen photo is shown');await p.click('#go');await p.waitForSelector('#review:not([hidden])',{timeout:30000});
await p.click('#approve');await p.waitForSelector('#opts .opt');ok(await opts()>=1,'photo upload -> approve');
// 10. Play vs bot: start, shoot until the game ends (or 12 of my shots), shots animate, log grows, quit
await p.click('#rand');await p.waitForSelector('#review:not([hidden])');await p.click('#vsBot1');await p.waitForSelector('#gameDlg[open]');
await p.click('#gDiff button:nth-child(3)');await p.click('#gStart');await p.waitForSelector('#gamePanel:not([hidden])');
await p.waitForFunction(()=>document.querySelector('#gStatus').textContent.length>0,null,{timeout:20000});
ok(await p.isVisible('#pYou')&&await p.isVisible('#pBot'),'scoreboard shows both players');
let sawAnim=false,mine=0;
for(;mine<12;mine++){
  if(await p.isVisible('#gOver'))break;
  await p.waitForSelector('#opts .opt .playbtn:not([disabled])',{timeout:30000});
  if(!(await p.$$eval('#opts .opt',e=>e.length)))break;
  const animSeen=p.waitForSelector('svg.anim',{timeout:8000}).then(()=>true,()=>false);
  await p.click('#opts .opt:nth-child(1) .playbtn');sawAnim=(await animSeen)||sawAnim;
  await p.waitForFunction(()=>!document.querySelector('svg.anim')&&(document.querySelector('#gOver:not([hidden])')||document.querySelector('#opts .opt .playbtn:not([disabled])')),null,{timeout:90000});
}
ok(sawAnim,'shots are animated');
ok(await p.$$eval('#gLog li',e=>e.length)>=3,'game log records the shots');
ok(mine>=1,'played '+mine+' shot(s); game over: '+await p.isVisible('#gOver')+' '+(await p.textContent('#gOverText')));
ok(await p.$eval('#segWrap',e=>e.hidden)&&await p.$eval('#undo',e=>e.hidden),'planner-only controls hidden in a game');
await p.screenshot({path:'/tmp/e2e-game.png'});
if(await p.isVisible('#gOver'))await p.click('#gDone');else await p.click('#gQuit');
await p.waitForSelector('#gamePanel[hidden]',{state:'attached',timeout:15000});ok(await p.isVisible('#segWrap'),'quit returns to the planner');
// 9. press animation css present
ok(await p.evaluate(()=>[...document.styleSheets[0].cssRules].some(r=>r.selectorText&&r.selectorText.includes('button:active'))),'buttons have pressed state');
ok(errs.length===0,'no page errors '+JSON.stringify(errs));
await p.screenshot({path:'/tmp/e2e.png',fullPage:true});
await b.close();console.log(fails?`${fails} FAILED`:'ALL PASSED');process.exit(fails?1:0)})();
