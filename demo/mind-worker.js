// One roll of the dice per worker, so that three futures are imagined at the same time.
import { Mind } from './mind.js';
const minds = {}; let info;
onmessage = async ({ data: { id, name, person, head, robot, meetings, paths, dice } }) => {
  try {
    info ??= await (await fetch('minds/minds.json')).json();
    minds[name] ??= new Mind(info[name], await (await fetch(`minds/${name}.bin`)).arrayBuffer());
    if (!paths) return postMessage({ id });
    minds[name].watch(person, head, robot, meetings); postMessage({ id, futures: minds[name].imagine(paths, dice) });
  } catch (e) { postMessage({ id, error: String(e) }) }
};
