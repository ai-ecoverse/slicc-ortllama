export function speech(talker, send) {
  let active;
  let queue = Promise.resolve();

  function cancel() {
    const turn = active;
    active = null;
    if (turn) queue = queue.then(() => turn.close());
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
      for await (const pcm of turn.append(delta, final)) {
        if (turn !== active) return;
        if (!pcm.length || !pcm.every(Number.isFinite))
          throw new Error('Invalid Dots Talker audio');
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
