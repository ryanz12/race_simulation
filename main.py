import pygame
import settings
import numpy as np
from simulation.geometry import segments_intersect
from simulation.render import draw_car
from simulation.car import Car
import simulation.track

track = simulation.track.Track()
track.generate_track()
track.generate_checkpoints()

t, outer_track, inner_track = track.get_track()
headings = track.get_headings()
checkpoints = track.get_checkpoints()

spawn_index = -25
spawn_x, spawn_y = t[spawn_index]
spawn_angle = headings[spawn_index]

car = Car(spawn_x, spawn_y, spawn_angle)

def main():
    next_checkpoint = 0
    lap_started = False
    laps_completed = 0
    lap_time = 0.0

    pygame.init()
    screen = pygame.display.set_mode(
        (settings.WIDTH, settings.HEIGHT)
    )
    pygame.display.set_caption(settings.TITLE)
    clock = pygame.time.Clock()

    running = True
    while running:
        dt = clock.tick(settings.FPS) / 1000

        if lap_started:
            lap_time += dt

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        keys = pygame.key.get_pressed()

        if keys[pygame.K_w]:
            car.accelerate(dt)
        else:
            car.brake(dt)

        steering = int(keys[pygame.K_d]) - int(keys[pygame.K_a])
        car.steer(steering, dt)

        previous_pos = np.array([car.x, car.y])
        car.update(dt)
        current_pos = np.array([car.x, car.y])

        if (segments_intersect(previous_pos, current_pos,
                               checkpoints[next_checkpoint][0], checkpoints[next_checkpoint][1])):
            if next_checkpoint == 0:
                if lap_started:
                    laps_completed += 1

                    lap_time = 0.0
                else:
                    lap_started = True
            next_checkpoint = (next_checkpoint + 1) % len(checkpoints)

        center = np.array([car.x, car.y])
        on_track = track.is_on_track(center, car.get_corners())

        if not on_track:
            car.reset(spawn_x, spawn_y, spawn_angle)
            next_checkpoint = 0
            laps_completed = 0
            lap_started = False
            lap_time = 0.0

        screen.fill(settings.BACKGROUND_COLOR)

        ### RENDERING ###
        # Track
        pygame.draw.polygon(screen, settings.TRACK_COLOR, outer_track)
        pygame.draw.polygon(screen, settings.BACKGROUND_COLOR, inner_track)

        for i, (start, end) in enumerate(checkpoints):
            if i == next_checkpoint:
                color = (60, 220, 100)
            else:
                color = (60, 180, 255)

            pygame.draw.line(screen, color, tuple(start), tuple(end), 5)

        # Car
        draw_car(screen, car)

        pygame.display.flip()

    pygame.quit()


if __name__ == '__main__':
    main()
