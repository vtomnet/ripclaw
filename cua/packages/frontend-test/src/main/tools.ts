import robot from '@jitsi/robotjs';

function sleep(ms: number) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

export async function computerTool() {
  const text = undefined;
  const c = undefined;
  const action = undefined;

  switch (action) {
  case 'key':
    robot.keyTap(text);
    break;

  case 'type':
    robot.typeStringDelayed(text);
    break;

  case 'mouse_move':
    robot.moveMouseSmooth(c.x, c.y);
    break;

  case 'left_click':
    robot.mouseClick('left');
    break;

  case 'left_click_drag':
    break;

  case 'right_click':
    robot.mouseClick('right');
    break;

  case 'middle_click':
    robot.mouseClick('middle');
    break;

  case 'double_click':
    robot.mouseClick('left', true);
    break;

  case 'screenshot':
    return robot.screen.capture();
    // NO BREAK

  case 'cursor_position':
    break;

  case 'left_mouse_down':
    robot.mouseToggle('down');
    break;

  case 'left_mouse_up':
    robot.mouseToggle('up');
    break;

  case 'scroll':
    if (direction === 'left') {
      x = -amount;
      y = 0;
    } else if (direction === 'right') {
      x = amount;
      y = 0;
    } else if (direction === 'up') {
      x = 0;
      y = amount;
    } else if (direction === 'down') {
      x = 0;
      y = -amount;
    } else {
      // error
    }
    robot.scrollMouse(direction, amount)
    break;

  case 'hold_key':
    robot.keyToggle(key, 'down');
    await sleep(duration);
    robot.keyToggle(key, 'up');
    break;

  case 'wait':
    await sleep(duration);
    break;

  case 'triple_click':
    for (let i = 0; i < 3; i++) {
      robot.mouseClick();
    }
    break;

  default:
    break;
  }

  return `${action} completed`;
}
