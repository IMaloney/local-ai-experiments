import fs from 'node:fs';
import path from 'node:path';
import {gunzipSync} from 'node:zlib';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {performance} from 'node:perf_hooks';
import {spawnSync} from 'node:child_process';

const root = path.dirname(fileURLToPath(import.meta.url));
const cache = path.join(root, 'assets');
const rev = '8bdecc4d2bdd3eb53f3c7961372f8b102ea86dd0';
const assets = [
  ['web/tinyasr.wasm', 'feaf674f85b66ff80243397f3c10f103d5eef92ffae277490601ea45af2eb0e7'],
  ['models/silero_vad.onnx.gz', '4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13'],
  ['models/en-ru-uk.tzf.gz', '5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53']
];
const digest = data => createHash('sha256').update(data).digest('hex');
function asset([file,hash],download) {
  const source = path.join(cache, path.basename(file));
  if (download && !fs.existsSync(source)) {
    console.log('Fetching ' + file);
    const res = spawnSync('curl',['-fLsS','--retry','2','--max-time','180',
      'https://raw.githubusercontent.com/dkaraush/tinyasr/' + rev + '/' + file],
      {maxBuffer: 50_000_000,stdio:['ignore','pipe','inherit']});
    if (res.status !== 0 || digest(res.stdout) !== hash) throw Error('Download failed validation: ' + file);
    fs.writeFileSync(source,res.stdout,{flag:'wx'});
  }
  if (!fs.existsSync(source)) throw Error('Missing assets. Run node transcribe.mjs --prepare first.');
  const bytes=fs.readFileSync(source);
  if (digest(bytes)!==hash) throw Error('Unexpected file content: '+file);
  return bytes;
}
function readWave(buf) {
  if (buf.toString('ascii',0,4)!=='RIFF' || buf.toString('ascii',8,12)!=='WAVE') throw Error('Use a PCM WAV.');
  let valid=false;
  for(let i=12; i+8<=buf.length;) {
    const key=buf.toString('ascii',i,i+4), size=buf.readUInt32LE(i+4);
    i+=8;
    if(i+size>buf.length) throw Error('Truncated WAV');
    if (key==='fmt ' && size>=16) valid=buf.readUInt16LE(i)===1 && buf.readUInt16LE(i+2)===1 &&
      buf.readUInt32LE(i+4)===16000 && buf.readUInt16LE(i+14)===16;
    if (key==='data' && valid && size>0 && !(size%2)) {
      const samples=new Float32Array(size/2);
      for (let k=0;k<samples.length;k++) samples[k]=buf.readInt16LE(i+k*2)/32768;
      return samples;
    }
    i+=size+(size%2);
  }
  throw Error('Expected mono signed 16-bit PCM WAV at 16000 Hz.');
}
function recognize(pcm,[wasm,vad,pack]) {
  const lib=new WebAssembly.Module(wasm);
  const x=new WebAssembly.Instance(lib,{env:{now:()=>performance.now()/1000}}).exports;
  const mem=()=>new Uint8Array(x.memory.buffer);
  function put(bytes){
    const ptr=x.tinyasr_alloc(bytes.length);
    mem().set(bytes,ptr);
    return [ptr,bytes.length];
  }
  function str(ptr) {
    const bytes=mem(), end=bytes.indexOf(0,ptr);
    if(end<0) throw Error('Malformed string returned by recognizer');
    return new TextDecoder().decode(bytes.subarray(ptr,end));
  }
  const model=put(gunzipSync(pack)), detect=put(gunzipSync(vad)), lang=put(Buffer.from('en\0'));
  const err=put(Buffer.alloc(512));
  const m=x.tinyasr_load(...model,...detect,...err);
  if(!m) throw Error(str(err[0]) || 'Cannot load model');
  x.tinyasr_dealloc(...model);
  x.tinyasr_dealloc(...detect);
  const file=x.tinyasr_file_new(m,lang[0],1,...err);
  if(!file) throw Error(str(err[0]) || 'Cannot start recognition');
  const words=[];
  function drain(){
    let p;
    while((p=x.tinyasr_file_next(file))) words.push(...JSON.parse(str(p)));
  }
  for(let off=0;off<pcm.length;off+=80000){
    const part=pcm.subarray(off,off+80000);
    const block=put(new Uint8Array(part.buffer,part.byteOffset,part.byteLength));
    x.tinyasr_file_push(file,block[0],part.length);
    x.tinyasr_dealloc(...block);
    drain();
  }
  x.tinyasr_file_finish(file);
  drain();
  x.tinyasr_file_free(file);
  x.tinyasr_free(m);
  x.tinyasr_dealloc(...err);
  x.tinyasr_dealloc(...lang);
  return words;
}
const [input,out]=process.argv.slice(2);
if(input==='--prepare'){
  fs.mkdirSync(cache,{recursive:true});
  for(const pair of assets) console.log(pair[0],asset(pair,true).length,'bytes verified');
  process.exit(0);
}
if(!input || !out) throw Error('Usage: node transcribe.mjs input.wav new-output-folder');
if(fs.existsSync(out)) throw Error('Choose a fresh output folder. No files overwritten.');
const buf=fs.readFileSync(input), pcm=readWave(buf);
const files=assets.map(a=>asset(a,false));
const words=recognize(pcm,files);
if(!words.length) throw Error('No speech detected.');
fs.mkdirSync(out);
const save=(name,value)=>fs.writeFileSync(path.join(out,name),value+'\n',{flag:'wx'});
save('words.json',JSON.stringify(words,null,2));
save('transcript.txt',words.map(w=>w.text).join(' '));
save('run.json',JSON.stringify({revision:rev,pack:'en-ru-uk.tzf.gz',download_bytes:files[2].length,
  audio_sha256:digest(buf),seconds:pcm.length/16000,language:'en',beam:1,node:process.version,
  platform:process.platform,arch:process.arch},null,2));
console.log(words.map(w=>w.text).join(' '));
writeCaptions(words,pcm.length/16000,save);
function writeCaptions(words,duration,save) {
  // Keep raw tokens intact. Split into short phrases for a vertical video.
  const cues=[];
  const line = a=>a.map(w=>w.text).join(' ');
  // Keep signs with numbers and avoid ending a line on a connecting word.
  function splitCost(text){
    if (/^(negative|positive|minus|plus|index)$/i.test(text)) return 50;
    if (/^(a|the|its|my|your|does|an|and|to|of|for|is|in|at|from|with|by|which|how)$/i.test(text)) return 4;
    return 0;
  }
  function wrap(a){
    if(line(a).length<=22 || a.length===1) return [line(a)];
    const scores=[];
    for(let i=1;i<a.length;i++){
      const rows=[line(a.slice(0,i)),line(a.slice(i))];
      const [l,r]=rows.map(s=>s.length);
      scores.push({rows, cost:Math.max(l,r)+.3*Math.abs(l-r)+splitCost(a[i-1].text)+30*Math.max(0,l-23,r-23)});
    }
    return scores.sort((a,b)=>a.cost-b.cost)[0].rows;
  }
  // Choose breaks across the sentence, so its last word doesn't land alone.
  const best = Array(words.length+1);
  best[words.length]={cost:0};
  for(let i=words.length-1; i>=0; i--){
    const first=words[i];
    if(typeof first.text!=='string' || !Number.isFinite(first.start) || !Number.isFinite(first.end) ||
       first.start<0 || first.end<first.start || first.start>words[i+1]?.start) throw Error('Inspect word timings.');
    for(let j=i;j<Math.min(i+9,words.length);j++){
      const w=words[j], after=words[j+1], span=w.end-first.start;
      const group=words.slice(i,j+1), rows=wrap(group);
      if(j>i && (span>3.25 || rows.some(s=>s.length>23))) break;
      const stop=!after || /[.!?]$/.test(w.text) || after.start-w.end>.48;
      if(!after || after.start>first.start){
        const cost=best[j+1].cost + 2 + (span-1.9)**2 + (j===i?5:0)
          + (rows.length===2 && splitCost(rows[0].split(" ").at(-1))>=50 ? 50 : 0)
          + (span<.75 ? 3:0) + (stop ? 0 : splitCost(w.text)+(/[,:]$/.test(w.text)?0:1));
        if(!best[i] || cost<best[i].cost) best[i]={cost,next:j+1,
          cue:{start:first.start,end:w.end,rows,words:group}};
      }
      if(stop) break;
    }
    if(!best[i]) throw Error('Review simultaneous words in words.json.');
  }
  for(let i=0;i<words.length;i=best[i].next) cues.push(best[i].cue);
  const stamp=s=>new Date(Math.round(s*1000)).toISOString().slice(11,23).replace('.',',');
  const blocks=cues.map((cue,i)=>{
    const next=cues[i+1]?.start??duration;
    cue.end=Math.min(next,Math.max(cue.end+.15,cue.start+.65));
    if(cue.end<=cue.start) throw Error('Review simultaneous cues in words.json.');
    return [i+1,stamp(cue.start)+' --> '+stamp(cue.end),...cue.rows].join('\n');
  });
  save('captions.srt',blocks.join('\n\n'));
  save('cues.json',JSON.stringify(cues,null,2));
}
