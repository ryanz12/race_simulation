import pygame
import settings
from simulation.render import draw_car
from simulation.car import Car
import simulation.track

track = simulation.track.Track()
track.generate_track()

t, outer_track, inner_track = track.get_track()
headings = track.get_headings()

x, y = t[105]
car = Car(x, y)
car.angle = headings[105]

def main():
    pygame.init()
    screen = pygame.display.set_mode(
        (settings.WIDTH, settings.HEIGHT)
    )
    pygame.display.set_caption(settings.TITLE)
    clock = pygame.time.Clock()

    running = True
    while running:
        dt = clock.tick(settings.FPS) / 1000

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
        car.update(dt)

        screen.fill(settings.BACKGROUND_COLOR)

        ### RENDERING
        # Track
        pygame.draw.polygon(screen, settings.TRACK_COLOR, outer_track)
        pygame.draw.polygon(screen, settings.BACKGROUND_COLOR, inner_track)

        # Car
        draw_car(screen, car)

        pygame.display.flip()

    pygame.quit()


if __name__ == '__main__':
    main()
