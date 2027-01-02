// Compiles the contracts to contracts/build.json. Run: npm i solc@0.8.28 && node contracts/build.js
const fs=require('fs'),path=require('path'),solc=require('solc');
const names=['AgentWallet.sol','TestToken.sol'];
const out=JSON.parse(solc.compile(JSON.stringify({language:'Solidity',sources:Object.fromEntries(names.map(n=>[n,{content:fs.readFileSync(path.join(__dirname,n),'utf8')}])),settings:{optimizer:{enabled:true,runs:200},evmVersion:'paris',outputSelection:{'*':{'*':['abi','evm.bytecode.object']}}}})));
for(const e of out.errors||[])console.log(e.formattedMessage);
if((out.errors||[]).some(e=>e.severity==='error'))process.exit(1);
const r={};for(const n of names)for(const [c,v] of Object.entries(out.contracts[n]))if(v.evm.bytecode.object)r[c]={abi:v.abi,bytecode:'0x'+v.evm.bytecode.object};
fs.writeFileSync(path.join(__dirname,'build.json'),JSON.stringify(r,null,1));console.log(Object.keys(r).join(', '));
