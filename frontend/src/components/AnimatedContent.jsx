'use client';

import { useEffect, useRef, useState } from 'react';

const AnimatedContent = ({
  children,
  distance = 20,
  direction = 'vertical',
  duration = 0.5,
  className = '',
  style,
  once,
  threshold,
  ease,
  blur,
  stagger,
  reverse,
  animateOpacity,
  scale,
  rotate,
  tilt,
  wipe,
  delay,
  staggerFrom,
  trigger,
  scrub,
  disappearAfter,
  disappearDuration,
  disappearEase,
  onStart,
  onComplete,
  onDisappearanceComplete,
  ...rest
}) => {
  return (
    <div
      className={className}
      style={{
        ...style,
        opacity: 1,
        transform: 'translate3d(0, 0, 0)',
        transition: `opacity ${duration}s cubic-bezier(0.16, 1, 0.3, 1), transform ${duration}s cubic-bezier(0.16, 1, 0.3, 1)`,
      }}
      {...rest}
    >
      {children}
    </div>
  );
};

export default AnimatedContent;
