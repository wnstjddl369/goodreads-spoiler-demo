import * as ort from './ort.wasm.min.mjs';
import { Tokenizer } from './tokenizers.min.mjs';

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('./', import.meta.url).href;
const thresholds = {standard: 0.050420381128787994, strong: 0.02359708398580551};
let resources;

async function load() {
  const read = async name => {
    const response = await fetch(new URL(name, import.meta.url));
    if (!response.ok) throw new Error('모델 파일을 내려받지 못했습니다.');
    return response.json();
  };
  const [spec, config, session] = await Promise.all([
    read('tokenizer.json'), read('tokenizer_config.json'),
    ort.InferenceSession.create(new URL('spoiler.onnx', import.meta.url).href, {executionProviders: ['wasm']})
  ]);
  return {tokenizer: new Tokenizer(spec, config), session};
}

function tensor(values) {
  return new ort.Tensor('int64', BigInt64Array.from(values, BigInt), [1, values.length]);
}

async function analyze(rows, mode) {
  if (!resources) {
    self.postMessage({status:'처음 실행할 때 모델과 실행 파일을 내려받습니다. 잠시 기다려 주세요.'});
    resources = load().catch(e => { resources = undefined; throw e; });
  }
  const {tokenizer, session} = await resources;
  const tokens = rows.map(row => tokenizer.encode(row.cleaned, {add_special_tokens:false}).ids);
  const result = [];
  for (let i=0; i<rows.length; i++) {
    self.postMessage({status:(i+1)+' / '+rows.length+'문장 판별 중…'});
    const target = tokens[i];
    if (!target.length) {
      result.push({text:rows[i].text, score:0, hide:true});
      continue;
    }
    const prev=(tokens[i-1] || []).slice(-31), next=(tokens[i+1] || []).slice(0,31);
    let total=0, count=0;
    for (let start=0; start<target.length; start+=160) {
      const window=target.slice(start,start+190);
      const ids=[101,...prev,102,...window,102,...next,102];
      const mask=Array(ids.length).fill(0);
      mask.fill(1,prev.length+2,prev.length+2+window.length);
      const outputs=await session.run({input_ids:tensor(ids),attention_mask:tensor(ids.map(()=>1)),target_mask:tensor(mask)});
      total+=outputs.logit.data[0]; count++;
      if (start+190>=target.length) break;
    }
    const score=1/(1+Math.exp(-total/count));
    result.push({text:rows[i].text,score,hide:score>=thresholds[mode]});
  }
  return result;
}

self.onmessage=async ({data})=>{
  try { self.postMessage({items:await analyze(data.rows,data.mode)}); }
  catch(e) { self.postMessage({error:'모델을 실행하지 못했습니다. 최신 Chrome 또는 Edge에서 다시 시도해 주세요. '+e.message}); }
};
