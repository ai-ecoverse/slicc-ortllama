export function speech(talker, send, schedule) {
  return streamTurns(
    talker,
    (epoch, pcm) => {
      if (pcm) send({ type: 'pcm', epoch, pcm, rate: talker.sampleRate }, [pcm.buffer]);
      else send({ type: 'complete', epoch });
    },
    schedule
  );
}

export function forwardPatches(acoustic, port) {
  const render = streamTurns(acoustic, (epoch, patch) => {
    if (patch) port.postMessage({ type: 'patch', epoch, delta: patch }, [patch.buffer]);
    else port.postMessage({ type: 'end', epoch });
  });
  return (event) => {
    if (event.type === 'cancel' || event.type === 'begin') port.postMessage(event);
    return render(event);
  };
}

function streamTurns(model, send, schedule = (step) => step()) {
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
      if (type === 'begin') active = model.turn();
      return queue;
    }
    const turn = active;
    const final = type === 'end';
    queue = queue.then(async () => {
      if (!turn || turn !== active) return;
      const chunks = turn.append(delta, final);
      while (turn === active) {
        const { done, value } = await schedule(() => chunks.next());
        if (done || turn !== active) break;
        if (!value.length || !value.every(Number.isFinite)) throw new Error('Invalid speech audio');
        send(epoch, value);
      }
      if (final && turn === active) {
        turn.close();
        active = null;
        send(epoch);
      }
    });
    return queue;
  };
}
