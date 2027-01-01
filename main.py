import pygame
import settings
from simulation.render import draw_car
from simulation.simulation import Simulation
from simulation.observation import get_observation
from simulation.controller import get_action


def main():
    sim = Simulation()

    pygame.init()
    screen = pygame.display.set_mode(
        (settings.WIDTH, settings.HEIGHT)
    )
    pygame.display.set_caption(settings.TITLE)
    clock = pygame.time.Clock()

    running = True

    observation = get_observation(sim.car, sim.track)

    while running:
        dt = clock.tick(settings.FPS) / 1000

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        action = get_action(observation)
        sim.step(action, dt)

        observation = get_observation(sim.car, sim.track)

        screen.fill(settings.BACKGROUND_COLOR)

        ### RENDERING ###
        # Track
        pygame.draw.polygon(screen, settings.TRACK_COLOR, sim.outer_track)
        pygame.draw.polygon(screen, settings.BACKGROUND_COLOR, sim.inner_track)

        for i, (start, end) in enumerate(sim.checkpoints):
            if i == sim.next_checkpoint:
                color = (60, 220, 100)
            else:
                color = (60, 180, 255)

            pygame.draw.line(screen, color, tuple(start), tuple(end), 5)

        # Car
        draw_car(screen, sim.car)

        for i, (start, end) in enumerate(sim.car.get_sensor_rays()):
            t = observation[i]
            hit = start + t * (end - start)

            pygame.draw.line(screen, (255, 255, 255), start, hit)

        pygame.display.flip()

    pygame.quit()


if __name__ == '__main__':
    main()
