/* Refresh the deterministic inputs and the software oracle from the repository. */
import { writeFileSync, mkdirSync } from 'node:fs';
import { vectors } from '../../bp_compare/reference.mjs';

const base = new URL('./fixtures/',import.meta.url);
mkdirSync(base,{recursive:true});
for (const shape of [[10,3,1],[10,6,3,2],[10,50,1]]) {
    const test=vectors(shape);
    writeFileSync(new URL(shape.join('-')+'.txt',base),test.text);
    console.log(shape.join('-'),test.params,'parameters, changes per layer',test.changed);
}
