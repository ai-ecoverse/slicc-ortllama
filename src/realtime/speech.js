export function speech(talker, send, schedule = (step) => step()) {
  let active;
  let queue = Promise.resolve();

  function cancel() {
    const turn = active;
    active = null;
    if (turn) queue = queue.finally(() => turn.close());
  }

  return ({ type, epoch, delta = '' }) => {
    if (type === 'cancel' || type === 'begin') {
      cancel();
      if (type === 'begin') active = talker.turn();
      return queue;
    }
    const turn = active;
    const final = type === 'end';
    queue = queue.then(async () => {
      if (!turn || turn !== active) return;
      const chunks = turn.append(delta, final);
      while (turn === active) {
        const { done, value: pcm } = await schedule(() => chunks.next());
        if (done || turn !== active) break;
        if (!pcm.length || !pcm.every(Number.isFinite)) throw new Error('Invalid speech audio');
        send({ type: 'pcm', epoch, pcm, rate: talker.sampleRate }, [pcm.buffer]);
      }
      if (final && turn === active) {
        turn.close();
        active = null;
        send({ type: 'complete', epoch });
      }
    });
    return queue;
  };
}
